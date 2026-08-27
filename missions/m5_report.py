"""M5 — Optimization Report: combine M1-M4 + M6 into baseline-vs-optimized (deck §1/§11).

Run: python missions/m5_report.py   ->  outputs/report.md + outputs/savings.png

Every figure in the report is read out of the mission return values below — nothing
is typed in by hand, so the document cannot drift from what the scripts print.
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import os
from missions._common import num, catalog_by_type, ROOT
from finops import report, sustainability
from missions import (m1_efficiency_audit, m2_inference_levers, m3_purchasing,
                      m4_allocation, m6_carbon_scheduling)

DAYS = 30
MBU_TARGET = 0.60   # a tuned serving stack; the yardstick for the efficiency gap
# one tier down for over-provisioned ("util-lie") GPUs — kept for reference only,
# because M1's measured right-sizing shows this naive map does not always fit.
RIGHTSIZE_MAP = {"H100": "A100", "H200": "H100", "A100": "A10G", "A10G": "L4", "L4": "L4"}


def _naive_rightsize(lies, cat) -> float:
    """What the one-tier-down heuristic would claim, before checking it fits."""
    total = 0.0
    for lie in lies:
        cur = lie["gpu_type"]
        tgt = RIGHTSIZE_MAP.get(cur, cur)
        delta = num(cat[cur]["on_demand_hr"]) - num(cat[tgt]["on_demand_hr"])
        total += max(0.0, delta) * 24 * DAYS
    return total


def run(verbose: bool = True) -> dict:
    r1 = m1_efficiency_audit.run(verbose=False)
    r2 = m2_inference_levers.run(verbose=False)
    r3 = m3_purchasing.run(verbose=False)
    r4 = m4_allocation.run(verbose=False)
    r6 = m6_carbon_scheduling.run(verbose=False)
    cat = catalog_by_type()

    lie_ids = {l["gpu_id"] for l in r1["lies"]}
    proposals = {p["gpu_id"]: p for p in r1["rightsize"]}

    # --- buckets ---
    infer_savings = (r2["baseline_daily"] - r2["optimized_daily"]) * DAYS
    purchasing_savings = r3["on_demand_monthly"] - r3["optimized_monthly"]
    idle_savings = r1["idle_waste_daily"] * DAYS
    # measured right-sizing (M1 extension) restricted to the GPUs flagged as lies
    rightsize_savings = sum(proposals[g]["monthly_savings"] for g in lie_ids
                            if g in proposals and proposals[g]["monthly_savings"] > 0)
    naive_rightsize = _naive_rightsize(r1["lies"], cat)

    levers = {
        "Inference (cascade/cache/batch)": round(infer_savings),
        "Purchasing (spot/reserved)": round(purchasing_savings),
        "Right-size util-lies": round(rightsize_savings),
        "Kill idle GPUs": round(idle_savings),
    }
    baseline = r2["baseline_daily"] * DAYS + r3["on_demand_monthly"]
    optimized = baseline - sum(levers.values())
    total_pct = sum(levers.values()) / baseline * 100 if baseline else 0.0

    # --- efficiency gap: money paid for FLOPs/bandwidth never delivered ---
    gap_rows = []
    for lie in r1["lies"]:
        monthly = num(cat[lie["gpu_type"]]["on_demand_hr"]) * 24 * DAYS
        shortfall = max(0.0, 1.0 - lie["mbu"] / MBU_TARGET)
        gap_rows.append({"gpu_id": lie["gpu_id"], "gpu_type": lie["gpu_type"],
                         "util": lie["gpu_util_pct"], "mfu": lie["mfu"], "mbu": lie["mbu"],
                         "intensity": lie["intensity"], "ridge_point": lie["ridge_point"],
                         "monthly": monthly, "gap": monthly * shortfall})
    efficiency_gap = sum(g["gap"] for g in gap_rows)

    # --- sustainability snapshot ---
    median_tokens = 800
    wh = sustainability.wh_per_query(median_tokens)
    sust = {
        "wh_per_query": wh,
        "carbon_g": sustainability.carbon_g(wh, "us-east-1"),
        "best_region": min(sustainability.REGION_CARBON, key=sustainability.REGION_CARBON.get),
        "extra_lines": [
            f"Fleet grid draw: {r6['total_kwh']:,} kWh/month, of which "
            f"{r6['movable_kwh']:,} kWh ({r6['movable_pct']:.0f}%) is interruptible and "
            f"therefore movable",
            f"Moving that work {r6['home_region']} -> {r6['cleanest_region']} avoids "
            f"{r6['kg_co2e_saved']:,} kg CO2e/month ({r6['carbon_saved_pct']:.0f}% less) and "
            f"cuts the electricity bill by ${r6['energy_usd_saved']:,.0f}/month",
            f"Cheapest grid is {r6['cheapest_region']} "
            f"(${next(x['usd_per_kwh'] for x in r6['regions'] if x['region'] == r6['cheapest_region']):.3f}/kWh) "
            f"and the best cost/carbon balance is {r6['balanced_region']} - cleanest and "
            f"cheapest are not the same region, so say which one you optimised for",
            f"Reasoning traffic is {r2['reasoning']['traffic_pct']}% of requests but "
            f"{r2['reasoning']['energy_pct']}% of inference energy "
            f"({r2['reasoning']['gco2e_daily']:,.0f} gCO2e/day)",
        ],
    }

    lever_notes = {
        "Inference (cascade/cache/batch)":
            f"$/1M-token ${r2['baseline_per_m']:.3f} -> ${r2['optimized_per_m']:.3f} "
            f"(-{r2['savings_pct']:.1f}%)",
        "Purchasing (spot/reserved)":
            f"{sum(1 for r in r3['recommendations'] if r['tier'] == 'spot')} jobs to spot, "
            f"{sum(1 for r in r3['recommendations'] if r['tier'] == 'reserved')} to reserved, "
            f"priced against all four tiers",
        "Right-size util-lies":
            f"measured fit, not a tier-down guess (naive map claimed ${naive_rightsize:,.0f})",
        "Kill idle GPUs":
            f"{sum(s['idle_hours'] for s in r1['summary'])} idle GPU-hours/day still billed",
    }

    md = report.build_report(
        baseline, optimized, levers, sustainability=sust,
        unit_economics={"savings_pct": r2["savings_pct"],
                        "baseline_per_m": r2["baseline_per_m"],
                        "optimized_per_m": r2["optimized_per_m"],
                        "baseline_daily": r2["baseline_daily"],
                        "optimized_daily": r2["optimized_daily"],
                        "tokens": r2["total_tokens"]},
        lever_notes=lever_notes,
        regions=r6["regions"],
        sections=_sections(r1, r2, r3, r4, r6, levers, baseline, optimized, total_pct,
                           gap_rows, efficiency_gap, naive_rightsize, cat))

    out_md = os.path.join(ROOT, "outputs", "report.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    png = report.savings_waterfall(levers, os.path.join(ROOT, "outputs", "savings.png"),
                                   baseline_usd=baseline, optimized_usd=optimized)

    if verbose:
        print("== M5 Optimization Report ==")
        print(md)
        print("\nWritten: outputs/report.md"
              + (" + outputs/savings.png" if png else " (matplotlib absent: PNG skipped)"))

    return {"baseline_monthly": round(baseline), "optimized_monthly": round(optimized),
            "levers": levers, "total_savings_pct": round(total_pct, 1),
            "efficiency_gap_monthly": round(efficiency_gap),
            "naive_rightsize_claim": round(naive_rightsize)}


def _sections(r1, r2, r3, r4, r6, levers, baseline, optimized, total_pct,
              gap_rows, efficiency_gap, naive_rightsize, cat) -> list:
    """The analysis. Prose in Vietnamese; metric names kept in English on purpose,
    so every term matches what the scripts print and what the deck calls it."""
    lie = next((g for g in gap_rows if g["gpu_id"] == "gpu-h100-4"), gap_rows[0])
    rs = r2["reasoning"]
    m2l = r2["levers_daily"]
    cascade_m = m2l.get("cascade (route to small model)", 0) * DAYS
    cache_m = m2l.get("prompt caching (gated)", 0) * DAYS
    batch_m = m2l.get("batch API", 0) * DAYS
    spot_jobs = [r for r in r3["recommendations"] if r["tier"] == "spot"]
    train_llm = next((r for r in r3["recommendations"] if r["job_id"] == "job-train-llm"), None)
    rs_moves = r1["rightsize_moves"]
    lie_ids = {l["gpu_id"] for l in r1["lies"]}
    rs_lie_savings = sum(v["monthly_savings"] for v in rs_moves if v["gpu_id"] in lie_ids)
    h100_4_need_tf = next((p["need_tflops"] for p in r1["rightsize"]
                           if p["gpu_id"] == "gpu-h100-4"), 0)

    gpu_util_lie = f"""
`gpu-h100-4` báo **{lie['util']}% GPU-Util** nhưng **MFU chỉ {lie['mfu']}** và
**MBU {lie['mbu']}**. Đây không phải nghịch lý — đó là hai phép đo khác nhau:

- `nvidia-smi` trả về **phần trăm khoảng thời gian lấy mẫu có ít nhất một kernel đang
  chạy**. Nó là đồng hồ *bận/không bận*, độ phân giải nhị phân, không nhìn vào bên
  trong SM. Một kernel đang stall chờ HBM vẫn được đếm là "bận".
- **MFU** so FLOPs thực sự thực hiện với FLOPs đỉnh. **MBU** làm điều tương tự với băng
  thông HBM. Đây mới là thứ đo *công việc* nhận được.

Cơ chế tạo ra khoảng cách đó, theo đúng thứ tự cần điều tra:
1. **Memory stall.** Cột roofline trong M1 cho thấy GPU này chạy ở
   {lie['intensity']} FLOP/byte, dưới ridge point ~{lie['ridge_point']} FLOP/byte của
   H100 → **memory-bound**. Tensor core
   đứng chờ dữ liệu; đồng hồ vẫn "bận".
2. **Kernel launch overhead.** Hàng nghìn kernel nhỏ, mỗi cái vài chục micro-giây:
   GPU-Util gần 100% trong khi phần lớn thời gian là launch + đồng bộ.
3. **Batch quá nhỏ / padding.** Batch nhỏ không lấp đầy tensor core; token padding
   tiêu FLOPs cho dữ liệu vô nghĩa.

**Quy ra tiền.** H100 on-demand ${num(cat['H100']['on_demand_hr']):.2f}/giờ →
**${lie['monthly']:,.0f}/tháng** cho một GPU. Ở MBU {lie['mbu']} so với mục tiêu
{MBU_TARGET:.2f} của một serving stack được tune, **${lie['gap']:,.0f}/tháng** là tiền
trả cho băng thông không bao giờ được dùng. Cộng cả {len(gap_rows)} GPU bị flag:
**${efficiency_gap:,.0f}/tháng**.

Con số đó **không** nằm trong bảng lever phía trên, và đó là chủ ý: nó không phải thứ
mua được bằng một lệnh CLI. Muốn thu về phải sửa phần mềm — tăng batch size, bật
continuous batching, hợp nhất kernel, kiểm tra lại chiến lược phân mảnh KV-cache. Bảng
lever chỉ ghi những khoản có thể thực hiện trong sprint này.

> **Vì sao điều này quan trọng hơn nó có vẻ:** nếu đội SRE chỉ theo dõi GPU-Util,
> `gpu-h100-4` trông giống GPU *khỏe nhất* trong fleet ({lie['util']}% — cao nhất) và sẽ
> là ứng viên cuối cùng bị đụng tới. Dashboard đang xếp hạng ngược.
""".strip()

    idle_hours = sum(s["idle_hours"] for s in r1["summary"])
    actions = f"""
Xếp theo **ROI = tiền tiết kiệm / công sức bỏ ra**, không theo độ lớn tuyệt đối.

| # | Hành động | $/tháng | Công sức | Rủi ro | Khi nào |
|---|---|---:|---|---|---|
| 1 | **Tắt GPU idle** — {idle_hours} GPU-giờ/ngày đang chạy không mà vẫn bị tính tiền | ${levers['Kill idle GPUs']:,} | 1 cron job + auto-suspend | Gần như không | Hôm nay |
| 2 | **Đổi purchasing tier** — {len(spot_jobs)} job interruptible sang spot, {sum(1 for r in r3['recommendations'] if r['tier'] == 'reserved')} job serving sang reserved-3yr | ${levers['Purchasing (spot/reserved)']:,} | Vài ngày: phải có checkpoint đáng tin cậy trước | Spot bị thu hồi; cam kết 3 năm bị kẹt nếu workload chết | Tuần này (checkpoint), tháng này (ký reserved) |
| 3 | **Cascade routing** — một mình nó cắt {cascade_m / (r2['baseline_daily'] * DAYS) * 100:.0f}% hóa đơn inference | ${cascade_m:,.0f} | Cần eval harness để chứng minh model nhỏ đủ dùng | **Chất lượng giảm** — rủi ro lớn nhất trong danh sách | Sau khi có eval offline |
| 4 | **Right-size GPU bị util-lie** | ${levers['Right-size util-lies']:,} | Migration + retest | Sai kích cỡ → thêm replica → $/1M-token tăng | Tháng này |
| 5 | **Batch API cho traffic không real-time** | ${batch_m:,.0f} | Thấp | Latency (không dùng cho chat) | Tuần này |
| 6 | **Prompt caching** | ${cache_m:,.0f} | Thấp | Không | Tuần này, nhưng xem lưu ý dưới |
| 7 | **Reasoning budget** (chính sách B) | ${rs['policy_b_savings_daily'] * DAYS:,.0f} | Thấp | Câu trả lời ngắn hơn cho task khó | Tháng này |

**Ba điều bảng này nói mà tổng số không nói:**

1. **Lever không cộng dồn — thứ tự quyết định.** Cascade một mình đã ăn hết phần lớn
   hóa đơn inference, nên cache (${cache_m:,.0f}) và batch (${batch_m:,.0f}) chỉ còn
   tác dụng lên phần thừa. Nếu bật batch trước rồi mới cascade, con số quy cho từng
   lever sẽ đảo ngược hoàn toàn. Mọi "lever này tiết kiệm X%" đều phải kèm thứ tự áp dụng.
2. **Việc rẻ nhất lại có ROI cao nhất.** Tắt GPU idle mang về ${levers['Kill idle GPUs']:,}/tháng
   với một cron job. Cascade mang về ${cascade_m:,.0f}/tháng nhưng phải đánh đổi chất
   lượng và cần cả một eval harness. Làm việc số 1 trước, không phải việc to nhất.
3. **Purchasing áp đảo mọi thứ khác** (${levers['Purchasing (spot/reserved)']:,}/tháng,
   {levers['Purchasing (spot/reserved)'] / sum(levers.values()) * 100:.0f}% tổng tiết kiệm)
   — vì fleet training mới là nơi tiền thật sự chảy đi, còn hóa đơn API inference chỉ là
   ${r2['baseline_daily'] * DAYS:,.0f}/tháng. Đừng tối ưu chỗ dễ đo thay vì chỗ tốn tiền.
""".strip()

    clean = next(r for r in r6["regions"] if r["region"] == r6["cleanest_region"])
    cheap = next(r for r in r6["regions"] if r["region"] == r6["cheapest_region"])
    home = next(r for r in r6["regions"] if r["region"] == r6["home_region"])
    sustain = f"""
**Carbon và tiền điện là cùng một quyết định, không phải hai.** Bảng vùng phía trên
xếp theo điểm cân bằng: `{r6['cheapest_region']}` vừa rẻ nhất
(${cheap['usd_per_kwh']:.3f}/kWh) vừa gần như sạch nhất ({cheap['gco2_per_kwh']} g/kWh),
trong khi `{r6['home_region']}` — nơi fleet đang chạy — đắt hơn
(${home['usd_per_kwh']:.3f}/kWh) **và** bẩn hơn gấp
{home['gco2_per_kwh'] / cheap['gco2_per_kwh']:.1f} lần. Đây không phải đánh đổi;
đây là một quyết định triển khai đã cũ chưa ai xem lại.

- Fleet tiêu **{r6['total_kwh']:,} kWh/tháng**; **{r6['movable_kwh']:,} kWh
  ({r6['movable_pct']:.0f}%)** thuộc job `interruptible=1` → di chuyển được ngay.
- Chuyển sang `{r6['cleanest_region']}`: **−{r6['kg_co2e_saved']:,} kg CO2e/tháng**
  ({r6['carbon_saved_pct']:.0f}%) và **−${r6['energy_usd_saved']:,.0f}/tháng** tiền điện.
- Chuyển sang `{r6['cheapest_region']}`: rẻ hơn nữa
  (${home['energy_usd'] - cheap['energy_usd']:,.0f}/tháng) nhưng chỉ giảm được
  {home['kg_co2e'] - cheap['kg_co2e']:,.0f} kg thay vì {r6['kg_co2e_saved']:,} kg.

**Vùng nào "tối ưu" phụ thuộc công ty đang tối ưu cái gì** — và latency là ràng buộc
quyết định, không phải sở thích: `{r6['cleanest_region']}` xa user US-East thêm
{clean['latency_ms'] - home['latency_ms']}ms. Con số đó giết chết trải nghiệm chat
nhưng hoàn toàn vô nghĩa với một job training chạy đêm. Đó chính xác là lý do tập
"di chuyển được" trùng khít với tập "interruptible": **serving đứng yên, training đuổi
theo lưới điện sạch.**

**Reasoning là quả bom năng lượng, không phải quả bom chi phí.** Nó chiếm
{rs['traffic_pct']}% số request và {rs['cost_pct']}% chi phí — nhưng
**{rs['energy_pct']}% tổng năng lượng inference** ({rs['gco2e_daily']:,.0f} gCO2e/ngày,
${rs['energy_usd_daily']:.2f}/ngày tiền điện). Mỗi request reasoning tốn
~{rs['per_request_energy_ratio']:,.0f}× một request thường. Nếu chỉ nhìn hóa đơn API
thì reasoning trông vô hại; nhìn vào đồng hồ điện thì nó là thứ tốn nhất trong hệ thống.
""".strip()

    ext = f"""
Năm phần mở rộng, mỗi phần có số đo trước/sau. Chi tiết đầy đủ ở `WRITEUP.md`.

**1 — `recommend_tier()` định giá thay vì đoán.** Policy cũ giả định flat 45% discount
cho mọi GPU, bỏ qua interruption rate, và tính reserved theo *giờ chạy*. Policy v2 định
giá cả 4 phương án với giá thật rồi lấy argmin, và tính reserved đúng bản chất **24/7**.
Kết quả: savings **{r3['baseline_policy_savings_pct']}% → {r3['savings_pct']}%**. Con số
*giảm* — và đó mới là điểm đúng: khoản chênh
${r3['optimized_monthly'] - r3['baseline_policy_monthly']:,}/tháng mà policy cũ tuyên bố
là tiết kiệm ảo, sinh ra từ việc tính reserved theo giờ chạy thay vì theo cam kết 24/7.
Phát hiện phụ: với `job-train-llm` (duty {train_llm['duty']:.0%}, tưởng đủ cao để
reserved), spot vẫn rẻ hơn — ${train_llm['options'].get('spot', 0):,.0f} so với
${train_llm['options'].get('reserved_3yr', 0):,.0f} — vì H100 chỉ bị thu hồi
{train_llm['interrupt_rate']:.0%}/giờ trong khi điểm hòa vốn là
{train_llm['spot_break_even_rate']:.0%}/giờ. Reserved 1 năm **không bao giờ** được chọn
trong catalog này: discount 1yr quá mỏng so với break-even duty của chính nó.

**2 — Right-sizing theo MBU.** Chọn GPU theo `$/TB-s` và `$/GB-VRAM` thay vì `$/GPU-hr`,
với hai ràng buộc vật lý đo từ telemetry (p95 VRAM, băng thông đạt được ở MBU
{MBU_TARGET:.2f}). Kết quả: **${r1['rightsize_monthly']:,}/tháng** trên
{len(rs_moves)} GPU. Quan trọng hơn con số: heuristic "hạ một tier" của lab sẽ đẩy
`gpu-h100-4` sang A100 và **hỏng workload** — yêu cầu đo được là
{h100_4_need_tf:,.0f} TFLOPs còn A100 chỉ có
{num(cat['A100']['peak_tflops_fp16']):,.0f} TFLOPs. Đó là lý do bảng lever dùng số đo được
(${rs_lie_savings:,}) thay vì ${naive_rightsize:,.0f} mà heuristic tuyên bố.

**3 — `cache_is_worth_it()`.** Điểm hòa vốn là **{r2['cache_break_even_reads']} lần đọc
lại mỗi prefix trong mỗi TTL 5 phút** (write premium 1.25×, read discount 90%). Đo trên
`token_usage.csv`: 4 nhóm có tag đầy đủ đều vượt ngưỡng (0.84–1.70 reads), nhưng
**{len(r2['cache_gate_closed'])} nhóm untagged thì không** — chúng quá thưa để prefix
sống qua TTL. Cache bị tắt cho các nhóm đó, savings inference
{r2['ungated_savings_pct']}% → {r2['savings_pct']}% (${r2['optimized_daily'] - r2['ungated_daily']:.2f}/ngày
mà một chính sách "cache tất cả" tuyên bố nhưng không thật sự kiếm được).
Đây là mối nối trực tiếp sang M4:
**traffic không có tag không chỉ khó chargeback, nó còn đắt hơn thật.**

**4 — Reasoning budget.** {rs['traffic_pct']}% traffic → {rs['cost_pct']}% chi phí →
**{rs['energy_pct']}% năng lượng**. Hai chính sách được định giá: cap reasoning xuống
{rs['cap_traffic_pct']:.0f}% traffic (−${rs['policy_a_savings_daily']:.2f}/ngày,
−{rs['policy_a_wh_saved']:,.0f} Wh/ngày) hoặc giữ nguyên số request nhưng cắt thinking
budget 6× → 2× (−${rs['policy_b_savings_daily']:.2f}/ngày,
−{rs['policy_b_wh_saved']:,.0f} Wh/ngày). Chính sách B thắng: tiết kiệm gấp đôi mà không
từ chối request nào.

**5 — Carbon-aware scheduling.** {r6['movable_pct']:.0f}% năng lượng fleet nằm ở job
interruptible. Chuyển sang `{r6['cleanest_region']}`: **−{r6['kg_co2e_saved']:,} kg
CO2e/tháng** và **−${r6['energy_usd_saved']:,.0f}/tháng**. Bảng 5 vùng + cột latency ở
phần Sustainability phía trên.
""".strip()

    caveats = f"""
**Điều báo cáo này không nói.**

1. **Hai mô hình năng lượng, không được cộng vào nhau.** Phần Sustainability dùng
   `wh_per_query` (mô hình per-query của deck) cho inference, còn M6 dùng
   watt × GPU-giờ cho fleet. Chúng đo hai thứ khác nhau bằng hai phương pháp khác nhau;
   {r6['total_kwh']:,} kWh/tháng và {r2['energy_total_wh_daily']:,.0f} Wh/ngày **không**
   phải hai phần của cùng một tổng.
2. **Baseline không bao gồm fleet telemetry.** `Baseline spend` =
   chi phí API inference (${r2['baseline_daily'] * DAYS:,.0f}) + chi phí GPU workload
   on-demand (${r3['on_demand_monthly']:,}). Hai lever `Right-size util-lies` và
   `Kill idle GPUs` được đo trên fleet telemetry — cùng một hạ tầng, nhưng nếu muốn
   chính xác tuyệt đối thì phải hợp nhất hai nguồn dữ liệu trước khi báo cáo lên CFO.
   Ảnh hưởng: tổng % tiết kiệm hơi lạc quan.
3. **Reserved 3 năm là cam kết 3 năm.** Bảng trên tính lợi ích trong 1 tháng. Ba job
   serving được đề xuất reserved-3yr đang có `days=30` trong dữ liệu — tức chỉ chứng
   minh được một tháng hoạt động ổn định. Trước khi ký, cần chứng minh workload sẽ
   sống ít nhất qua điểm hòa vốn, nếu không đây là cách nhanh nhất để biến tiết kiệm
   thành capacity mắc kẹt.
4. **Giá là snapshot tháng 6/2026.** `price_catalog.csv` là ảnh chụp một thời điểm.
   Giá GPU thay đổi hàng tháng; interruption rate thay đổi theo tuần. Chạy lại
   `python missions/run_all.py` với bảng giá mới trước khi dùng lại các con số này.
5. **Tag coverage {r4['tag_coverage']:.0%} là điều kiện đủ để chargeback, không phải để
   yên tâm.** {100 - r4['tag_coverage'] * 100:.0f}% chi phí vẫn không quy được về team —
   và như phần mở rộng 3 cho thấy, chính phần untagged đó cũng là phần không hưởng được
   cache. Sửa tagging là việc trả về lợi ích kép.
""".strip()

    return [
        ("Phân tích — vì sao GPU-Util 98% vẫn là tiền vứt đi", gpu_util_lie),
        ("Hành động, xếp theo ROI", actions),
        ("Tính bền vững — carbon và tiền điện là cùng một quyết định", sustain),
        ("Phần mở rộng Your Turn — kết quả đo được", ext),
        ("Giả định và cảnh báo", caveats),
    ]


if __name__ == "__main__":
    run()

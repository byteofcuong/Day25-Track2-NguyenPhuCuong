# Lab 25 — GPU FinOps: Báo cáo phân tích

**Sinh viên:** Nguyễn Phú Cường · **Track 2 (Infrastructure) · Day 25**
**Deliverables:** `outputs/report.md`, `outputs/savings.png`, `outputs/focus_export.csv`
**Kiểm tra:** `python verify.py` → **11/11 passed** · `pytest -q` → **30 passed**
(15 test gốc của giảng viên, không sửa một dòng nào, cộng 15 test tôi tự viết cho
phần mở rộng trong `tests/test_extensions.py`)

---

## 1. Baseline vs. Optimized

| | Baseline | Optimized | Thay đổi |
|---|---:|---:|---:|
| Tổng chi phí GPU / tháng | $27,133 | $15,140 | **−$11,993 (−44.2%)** |
| `$/1M-token` (inference) | $6.488 | $1.139 | **−82.5%** |
| Token phục vụ / ngày | 7,533,027 | 7,533,027 | không đổi |

Điểm cần nhấn: **số token đầu ra không giảm một token nào**. Toàn bộ tiết kiệm đến từ
*cách* phục vụ token, không phải từ việc phục vụ ít đi. Đó chính là lý do đơn vị đo phải
là `$/1M-token` chứ không phải `$/GPU-giờ` — `$/GPU-giờ` chỉ nói bạn **trả** bao nhiêu,
không nói bạn **nhận** được gì.

## 2. Phân tích từng đòn bẩy

| Đòn bẩy | $/tháng | % tổng tiết kiệm | Nguồn |
|---|---:|---:|---|
| Purchasing (spot / reserved) | $9,788 | 81.6% | M3 |
| Inference (cascade + cache + batch) | $1,209 | 10.1% | M2 |
| Kill idle GPUs | $600 | 5.0% | M1 |
| Right-size util-lies | $396 | 3.3% | M1 (ext 2) |

**Đòn bẩy nào lớn nhất? Purchasing — và không hề gần.** Nó chiếm 81.6% tổng tiết kiệm,
vì fleet training/serving mới là nơi tiền thật sự chảy đi ($25,667/tháng on-demand),
còn toàn bộ hóa đơn API inference chỉ là $1,466/tháng. Bài học: **đừng tối ưu chỗ dễ đo
thay vì chỗ tốn tiền.** Dashboard token đẹp và dễ theo dõi hơn hóa đơn compute rất nhiều.

**Bên trong inference, thứ tự áp dụng quyết định con số.** Phân rã biên (áp dụng lần lượt):

| Lever | $/ngày | % baseline inference |
|---|---:|---:|
| Cascade (route sang model nhỏ) | $37.40 | 76.5% |
| Batch API | $1.80 | 3.7% |
| Prompt caching (đã qua gate) | $1.10 | 2.3% |

Cascade một mình ăn 76.5% hóa đơn, nên cache và batch chỉ còn tác dụng lên phần thừa.
**Nếu bật batch trước rồi mới cascade, con số quy cho từng lever sẽ đảo ngược hoàn toàn.**
Mọi phát biểu dạng "lever X tiết kiệm Y%" đều vô nghĩa nếu không kèm thứ tự áp dụng —
đây là lỗi phổ biến nhất khi báo cáo FinOps lên ban lãnh đạo.

Và **ROI không tỉ lệ với độ lớn**: tắt GPU idle mang về $600/tháng chỉ với một cron job,
trong khi cascade mang về $1,122/tháng nhưng đòi hỏi cả một eval harness và chấp nhận
rủi ro chất lượng. Việc số 1 phải là việc rẻ nhất, không phải việc to nhất.

## 3. GPU-Util Lie

Hai GPU bị flag: **`gpu-h100-4`** (98.2% util / MFU 0.194 / MBU 0.207) và
**`gpu-a10g-1`** (96.9% util / MFU 0.268 / MBU 0.302).

`nvidia-smi` trả về **phần trăm khoảng lấy mẫu có ít nhất một kernel đang chạy** — một
đồng hồ bận/không-bận, độ phân giải nhị phân, không nhìn vào bên trong SM. Một kernel
đang stall chờ HBM vẫn được đếm là "bận". MFU/MBU thì so công việc thực hiện được với
công suất đỉnh — đó mới là thứ đo *giá trị nhận được*.

Cơ chế tạo ra khoảng cách, theo thứ tự cần điều tra:
1. **Memory stall.** `gpu-h100-4` chạy ở 245.4 FLOP/byte, dưới ridge point ~295.5 của
   H100 → memory-bound. Tensor core đứng chờ dữ liệu, đồng hồ vẫn quay.
2. **Kernel launch overhead** — hàng nghìn kernel vài chục micro-giây, GPU-Util gần 100%
   trong khi phần lớn thời gian là launch + đồng bộ.
3. **Batch quá nhỏ / padding** — không lấp đầy tensor core, FLOPs tiêu cho token rác.

**Tác động tài chính:** H100 on-demand $2.50/giờ = **$1,800/tháng cho một GPU**. Ở MBU
0.207 so với mục tiêu 0.60 của serving stack được tune, **$1,179/tháng** là tiền trả cho
băng thông không bao giờ dùng tới. Cộng cả hai GPU bị flag: **$1,537/tháng**.

Con số này **cố tình không nằm trong bảng lever** của báo cáo, vì nó không mua được bằng
một lệnh CLI — muốn thu về phải sửa phần mềm (tăng batch size, continuous batching, hợp
nhất kernel, xem lại chiến lược phân mảnh KV-cache). Bảng lever chỉ ghi những khoản thực
hiện được trong sprint này.

> **Hệ quả nguy hiểm nhất:** nếu đội SRE chỉ theo dõi GPU-Util, `gpu-h100-4` trông giống
> GPU **khỏe nhất** fleet (98.2%, cao nhất) và sẽ là ứng viên **cuối cùng** bị đụng tới.
> Dashboard đang xếp hạng ngược, và không ai biết cho đến khi có người đo MFU.

## 4. Phần mở rộng đã làm (5/5)

### Ext 1 — `recommend_tier()` định giá thay vì đoán
**File:** `finops/pricing.py` (`recommend_tier_v2`, `SPOT_INTERRUPT_RATE`,
`spot_break_even_interrupt_rate`, `effective_discount`, `reserved_monthly_cost`),
`missions/m3_purchasing.py`.

Policy cũ có ba lỗi, không phải một:
1. Giả định **flat 45% discount** cho mọi GPU. Thực tế trong catalog: H100 44.0%,
   A100 44.1%, A10G 40.0%, L4 43.8% → break-even duty lần lượt 56%, 56%, **60%**, 56%.
   Một job A10G duty 57% sẽ bị policy cũ đẩy sang reserved và **lỗ tiền**.
2. **Bỏ qua interruption rate** — đưa job lên spot vô điều kiện.
3. **Tính reserved theo giờ *chạy*.** Reserved là cam kết dung lượng, bill 24/7 dù có
   dùng hay không. Đây chính là lý do khái niệm `break_even_utilization()` tồn tại; code
   cũ tự mâu thuẫn với chính khái niệm nó dạy.

v2 định giá cả bốn phương án (on-demand / spot+checkpoint / reserved-1yr / reserved-3yr)
với giá thật rồi lấy argmin.

**Kết quả đo được: savings 39.1% → 38.1%.** Con số *giảm* — và đó mới là kết quả đúng:
$252/tháng mà policy cũ tuyên bố là tiết kiệm ảo do bill sai reserved. Một báo cáo FinOps
mất uy tín không phải vì con số nhỏ, mà vì con số không đứng vững khi bị kiểm tra.

Hai phát hiện phụ:
- **`job-train-llm` (duty 83%) vẫn nên dùng spot, không phải reserved**: spot $7,524 vs
  reserved-3yr $8,064 vs on-demand $12,000. Vì H100 chỉ bị thu hồi ~3%/giờ trong khi
  điểm hòa vốn là **127%/giờ** — discount spot sâu đến mức rủi ro gián đoạn *không phải*
  ràng buộc quyết định. Ràng buộc thật là: job có checkpoint được hay không.
- **Reserved 1 năm không bao giờ được chọn** trong catalog này. Discount 1yr chỉ 17–25%,
  quá mỏng so với break-even duty của chính nó (75–83%). 1yr chỉ có ý nghĩa khi bạn
  *không thể* cam kết 3 năm, chứ không phải khi bạn muốn "an toàn hơn".

Ma trận GPU type × duty cycle × interruptible được in ra ở cuối M3.

### Ext 2 — Right-sizing theo MBU
**File:** `missions/m1_efficiency_audit.py` (`catalog_efficiency`, `rightsize`).

Tính `$/GB-VRAM`, `$/TB-s`, `$/TFLOP` cho cả 7 GPU, rồi với mỗi GPU trong fleet, chọn box
rẻ nhất **thỏa hai ràng buộc vật lý đo từ telemetry**: đủ HBM cho p95 `mem_used_gb`
(+10% headroom cho KV-cache) và đủ băng thông đỉnh để đạt băng thông đang dùng ở MBU 0.60.

**Kết quả: $2,376/tháng trên 6 GPU** (H100 → MI300X, −22.0% mỗi GPU).

**Tại sao không chọn GPU rẻ nhất theo `$/GPU-hr`?** Vì L4 ($0.80/giờ, rẻ nhất catalog) có
24GB VRAM và 0.30 TB/s, trong khi các GPU H100 cần 72GB và 2.87 TB/s. Một box không giữ
nổi weights thì không load được model; một box không đủ băng thông thì tok/s sụt, phải
chạy thêm replica → **`$/GPU-hr` giảm nhưng `$/1M-token` tăng**. Đúng cái bẫy mà cả lab
này nói về. Ca cận biên đẹp nhất: `gpu-a10g-0` cần 0.302 TB/s, L4 có đúng 0.30 TB/s — rẻ
hơn 20% nhưng thiếu băng thông 0.7%, và vì thế bị loại.

Phát hiện quan trọng hơn con số: **heuristic "hạ một tier" mà M5 gốc dùng
(`RIGHTSIZE_MAP`) sẽ đẩy `gpu-h100-4` sang A100 và làm hỏng workload** — yêu cầu đo được
là 489 TFLOPs, A100 chỉ có 312. Vì vậy tôi đã thay lever `Right-size util-lies` trong M5
bằng con số đo được (**$396**) thay vì $655 mà heuristic tuyên bố.

### Ext 3 — `cache_is_worth_it()`
**File:** `finops/pricing.py` (`cache_break_even_reads`, `cache_is_worth_it`),
`missions/m2_inference_levers.py` (`cache_read_stats`).

Công thức: `reads × (1 − read_discount) > (write_cost_mult − 1) + storage_cost_ratio`.

**Cần đọc lại bao nhiêu lần?** Với write premium 1.25× (TTL 5 phút của Anthropic) và
read discount 90%: **0.278 lần đọc lại mỗi prefix trong mỗi TTL**. Với TTL 1 giờ
(premium 2.0×): 1.11 lần.

**Dataset có đạt ngưỡng không? Có, nhưng không phải toàn bộ.** Đo trên `token_usage.csv`,
nhóm theo (team, project) và đếm re-read *trong từng cửa sổ TTL 5 phút*:

| Cache group | hits | writes | avg reads | qua gate? |
|---|---:|---:|---:|---|
| assistant/chat | 732 | 271 | 1.70 | ✅ |
| search/web-search | 573 | 255 | 1.25 | ✅ |
| rag/doc-qa | 517 | 241 | 1.15 | ✅ |
| eval/nightly-eval | 381 | 207 | 0.84 | ✅ |
| search/(untagged) | 56 | 48 | 0.17 | ❌ |
| assistant/(untagged) | 58 | 55 | 0.05 | ❌ |
| rag/(untagged) | 49 | 47 | 0.04 | ❌ |
| eval/(untagged) | 34 | 33 | 0.03 | ❌ |

**4 nhóm untagged trượt ngưỡng** — quá thưa để prefix sống qua TTL. Gate đóng, 137,203
token cached bị tính giá đầy đủ, savings inference **82.6% → 82.5%** ($0.10/ngày mà chính
sách "cache tất cả" tuyên bố nhưng không thật sự kiếm được).

Điểm mấu chốt: **thứ phải vượt ngưỡng là số lần đọc lại *trong TTL*, không phải cache hit
rate.** Một prefix được đọc 500 lần/ngày nhưng chỉ 1 lần mỗi 5 phút thì không bao giờ thu
được chiết khấu. Và đây là mối nối trực tiếp sang M4: **traffic không có tag không chỉ khó
chargeback — nó còn thật sự đắt hơn.**

### Ext 4 — Ngân sách Reasoning
**File:** `missions/m2_inference_levers.py`, section trong `outputs/report.md`.

| Segment | % traffic | % chi phí | % năng lượng |
|---|---:|---:|---:|
| reasoning | 8.4% | 16.3% | **94.0%** |
| plain | 91.6% | 83.7% | 6.0% |

**Reasoning là quả bom năng lượng, không phải quả bom chi phí.** 11,319 gCO2e/ngày,
$3.57/ngày tiền điện. Mỗi request reasoning tốn **~173× một request thường**.

**Tại sao ~80× (thực đo 173×)?** Deck cho hệ số 80× cho mỗi *query* reasoning; trong
dataset này request reasoning còn mang thêm ~6× output token, nên tỉ lệ per-request đo
được là tích của hai yếu tố. Cơ chế vật lý: chain-of-thought được sinh **tuần tự từng
token**, và decode là memory-bound — mỗi token "suy nghĩ" bắt buộc đọc lại toàn bộ weight
set từ HBM. Năng lượng đó là công việc thật, không phải overhead.

Hai chính sách được định giá:

| Chính sách | $/ngày tiết kiệm | Wh/ngày tiết kiệm |
|---|---:|---:|
| A — cap reasoning xuống 5% traffic (81 request bị từ chối thinking budget) | $0.47 | 11,979 |
| B — giữ nguyên số request, cắt thinking budget 6× → 2× | **$0.93** | **19,858** |

**Chính sách B thắng**: tiết kiệm gấp đôi mà **không từ chối request nào**. Routing rule
đề xuất: reasoning không phải công tắc bật/tắt mà là **ngân sách token** — cấp thinking
budget theo độ phức tạp ước lượng của task, mặc định thấp, chỉ nâng khi self-consistency
check thất bại ở mức thấp.

### Ext 5 — Carbon-aware Scheduling
**File:** `missions/m6_carbon_scheduling.py` (mission mới, đã thêm vào `run_all.py`).

Fleet tiêu **5,895 kWh/tháng**, trong đó **4,227 kWh (72%)** thuộc job `interruptible=1`
→ di chuyển được ngay mà không cần xin phép product team.

| Region | $/kWh | gCO2/kWh | Tiền điện $/tháng | tCO2e/tháng | RTT ms |
|---|---:|---:|---:|---:|---:|
| us-east-wa | 0.055 | 90 | $232 | 0.38 | 60 |
| us-west-2 | 0.070 | 120 | $296 | 0.51 | 70 |
| europe-north1 | 0.090 | 30 | $380 | 0.13 | 110 |
| us-east-1 *(hiện tại)* | 0.120 | 380 | $507 | 1.61 | 15 |
| europe-central2 | 0.180 | 660 | $761 | 2.79 | 120 |

**Chuyển toàn bộ job interruptible sang `europe-north1`: −1,479 kg CO2e/tháng (−92%) và
−$127/tháng tiền điện.**

**Vùng nào "tối ưu" thật sự? Phụ thuộc công ty đang tối ưu cái gì:**
- **Rẻ nhất** → `us-east-wa`: tiết kiệm $275/tháng nhưng vẫn thải 0.38 tCO2e.
- **Sạch nhất** → `europe-north1`: giảm 1,479 kg, *và* vẫn rẻ hơn `us-east-1` $127/tháng.
- **Cân bằng nhất** → `us-east-wa`: $275/tháng + 1,226 kg.
- **Tệ nhất** → `europe-central2`: lưới than 660 g/kWh ở giá $0.18/kWh — vừa bẩn vừa đắt.

Điểm quan trọng: **carbon và tiền không phải đánh đổi ở đây.** `us-east-1` vừa đắt hơn
vừa bẩn hơn `us-east-wa` gấp 4.2 lần. Việc fleet đang chạy ở đó là một quyết định triển
khai cũ chưa ai xem lại, không phải một sự đánh đổi có chủ đích.

**Ràng buộc thật là latency, không phải sở thích:** `europe-north1` xa user US-East thêm
95ms. Con số đó giết chết trải nghiệm chat nhưng hoàn toàn vô nghĩa với job training chạy
đêm. Đó chính xác là lý do tập "di chuyển được" trùng khít với tập "interruptible":
**serving đứng yên, training đuổi theo lưới điện sạch.**

## 5. Ba hành động đầu tiên nếu tôi là FinOps lead của NimbusAI

**1. Tắt GPU idle — làm trong hôm nay.** $600/tháng, một cron job + auto-suspend, rủi ro
gần như bằng không. Không phải vì nó lớn nhất, mà vì nó là thứ duy nhất tôi có thể giao
kết quả trong 24 giờ. Uy tín của một FinOps lead mới đến từ lần giao hàng đầu tiên.

**2. Xây checkpointing đáng tin cậy, rồi chuyển purchasing tier — trong quý này.**
$9,788/tháng, 81.6% toàn bộ cơ hội. Nhưng thứ tự quan trọng: checkpoint **trước**, spot
**sau**. Phân tích cho thấy điểm hòa vốn interruption rate là 127%/giờ với H100 — nghĩa
là rủi ro gián đoạn chưa bao giờ là ràng buộc; ràng buộc là job có checkpoint được không.
Với reserved-3yr cho 3 job serving, tôi **không ký ngay**: dữ liệu mới chứng minh 30 ngày
hoạt động ổn định, cần thêm bằng chứng workload sống qua điểm hòa vốn trước khi khóa vốn
3 năm.

**3. Sửa tag coverage lên >98% — song song, tuần này.** Nghe như việc hành chính, nhưng
phân tích Ext 3 cho thấy chính phần untagged là phần **không hưởng được prompt cache**
(4/8 nhóm trượt break-even). Sửa tagging trả về lợi ích kép: chargeback đứng vững *và*
chi phí thật sự giảm. Đây là loại phát hiện chỉ xuất hiện khi nối hai mission lại với
nhau, và là lý do tôi không dừng ở việc chạy từng script riêng lẻ.

**Việc tôi cố tình KHÔNG làm trước:** cascade routing. Nó là lever inference lớn nhất
($1,122/tháng) nhưng cũng là thứ duy nhất trong danh sách có thể **làm giảm chất lượng sản
phẩm**. Tôi sẽ không đụng vào cho đến khi có eval harness offline chứng minh model nhỏ đủ
dùng cho 80% traffic. Tiết kiệm $1,122/tháng không đáng để đánh đổi một sự cố chất lượng.

---

## Phụ lục A — Trả lời các câu hỏi phân tích trong `Guide.md`

**§4.3 Mission 1**
1. GPU util cao nhất là `gpu-h100-4` (98.2%) — MFU của nó chỉ **0.194**, thấp nhất fleet.
2. Xem mục 3 ở trên: memory stall (245.4 < ridge 295.5 FLOP/byte), kernel launch
   overhead, batch quá nhỏ.
3. Idle waste = $20/ngày → **$600/tháng**, bằng **2.2%** baseline $27,133.

**§5.4 Mission 2**
1. **Cascade** đóng góp lớn nhất: 76.5% baseline inference, so với batch 3.7% và cache 2.3%.
2. `discount_stack(batch=True, cache_hit_frac=1.0) = 0.05` vì chiết khấu **nhân** chứ
   không cộng: 50% (batch) × 10% (phần cached chỉ tính 10% giá) = 5% hóa đơn gốc = −95%.
3. **Không dùng batch khi có người đang chờ.** Batch API đánh đổi latency lấy 50% giá —
   hoàn hảo cho `eval` chạy đêm, không thể chấp nhận cho chat. Trong dataset này đúng là
   chỉ team `eval` có `is_batch=1`.

**§6.4 Mission 3**
1. 5 job dùng spot — tất cả đều là job `interruptible=1`, và với mỗi job, chi phí spot đã
   mô phỏng (kèm overhead checkpoint + rework) vẫn thấp hơn cả ba phương án còn lại.
2. "Effective hours > job hours" nghĩa là bạn **trả tiền cho giờ không tạo ra tiến độ**:
   ~3% overhead ghi checkpoint liên tục, cộng công việc phải làm lại kể từ checkpoint gần
   nhất mỗi lần bị thu hồi. Với H100 ở 3%/giờ và rework 0.5 giờ: 4,800 giờ job → 5,016 giờ
   phải trả.
3. `job-infer-search` (duty 75%) được đề xuất reserved-3yr và đúng về mặt giá, **nhưng tôi
   không đồng ý ký ngay**: dữ liệu chỉ có 30 ngày. Reserved-3yr là cam kết 1,095 ngày. Đây
   là cách nhanh nhất biến "tiết kiệm" thành capacity mắc kẹt nếu sản phẩm đổi hướng.

**§7.4 Mission 4**
1. Team tốn nhiều nhất: **`assistant` $2.59/ngày ≈ 30.6%** tổng $8.47/ngày. Kế đến
   `search` $2.49 (29.4%), `eval` $1.79 (21.1%), `rag` $1.60 (18.9%).
2. Tag coverage **92% ≥ 80%** → **đủ điều kiện chargeback**.
3. FOCUS quan trọng với multi-cloud vì mỗi nhà cung cấp có schema billing riêng. Không có
   chuẩn chung, mỗi lần thêm một provider là thêm một parser, một định nghĩa "cost" khác
   nhau, và không ai cộng được tổng. FOCUS chuẩn hóa `BilledCost`, `ChargePeriodStart`,
   `ServiceCategory`... để dữ liệu chi phí **portable** — đổi provider không phải viết lại
   toàn bộ hệ thống báo cáo.

## Phụ lục B — Oral Check (`Rubric.md`)

**1. GPU-Util 98% có nghĩa là GPU đang làm việc hiệu quả không?**
Không. Nó chỉ có nghĩa là "trong 98% khoảng lấy mẫu, có ít nhất một kernel đang chạy".
Một kernel đang stall chờ HBM vẫn được tính là bận. `gpu-h100-4` là bằng chứng: 98.2%
util nhưng MFU 0.194 — bạn trả tiền cho một H100 và nhận về 1/5 số FLOPs.

**2. Tại sao cần ≥80% tag coverage mới dám chargeback?**
Dưới ngưỡng đó bạn đang thu tiền dựa trên dữ liệu thiếu, và phần thiếu phải được phân bổ
theo tỷ lệ — tức là **team gắn tag tốt sẽ gánh chi phí của team không gắn tag**. Team bị
tính sai sẽ phản đối, và họ đúng. Một lần chargeback sai đủ để biến FinOps từ đối tác
thành đối thủ, và sau đó không ai gắn tag nữa. Showback không cần ngưỡng vì nó không
tính tiền; chargeback thì có, vì tiền làm cho sai số trở thành tranh chấp.

**3. Nếu 70% workload là interruptible, tối ưu purchasing thế nào?**
Đảo ngược mặc định: **spot-first**, không phải on-demand-first. Cụ thể (1) đầu tư
checkpointing trước tiên — nó là điều kiện tiên quyết, không phải tối ưu hóa; (2) tính
break-even interruption rate cho từng GPU type thay vì áp dụng "spot rủi ro quá" cho tất
cả — trong catalog này break-even là 98–294%/giờ, cao hơn rất nhiều so với reclaim rate
thực 2–15%; (3) reserved chỉ dành cho **lõi serving 24/7** không thể gián đoạn; (4) giữ
on-demand làm van an toàn khi spot pool cạn, không phải làm mặc định.

**4. `$/GPU-hr` vs `$/1M-token` — khi nào trái ngược nhau?**
Khi bạn mua box rẻ hơn nhưng throughput giảm nhiều hơn mức giảm giá. Ví dụ trong lab này:
L4 rẻ hơn A10G 20% ($0.80 vs $1.00) nhưng băng thông chỉ bằng một nửa (0.30 vs 0.60 TB/s).
Với workload memory-bound, tok/s tụt ~50% → cần gấp đôi replica → **`$/GPU-hr` giảm 20%
trong khi `$/1M-token` tăng 60%**. Trường hợp thứ hai: MFU thấp — hai team trả cùng
`$/GPU-hr` nhưng team tune tốt phục vụ gấp đôi số token.

**5. Tại sao LLM decode là memory-bound còn prefill là compute-bound?**
**Prefill** xử lý toàn bộ prompt cùng lúc → các phép nhân ma trận-ma trận lớn, mỗi byte
weight đọc lên được tái sử dụng cho hàng nghìn token → arithmetic intensity ~455 FLOP/byte,
**trên** ridge point ~295 của H100 → nghẽn ở compute.
**Decode** sinh một token mỗi bước → phép nhân ma trận-**vector**: phải đọc toàn bộ weight
set + KV-cache từ HBM chỉ để tạo ra một token → intensity ~1–2 FLOP/byte, **dưới** ridge
point rất xa → nghẽn ở băng thông. Đây chính là lý do prefill/decode disaggregation có
lãi: hai pha có profile tài nguyên trái ngược nhau, ghép chung trên một GPU thì luôn có
một pha lãng phí.

---

## Phụ lục C — Cách chạy lại

```bash
pip install -r requirements.txt
python data/generate.py          # dữ liệu tất định, seed=25
python verify.py                 # 11/11 checks passed
pytest -q                        # 30 passed (15 gốc + 15 test extension)
python missions/run_all.py       # M1 → M4, M6, M5
```

Đầu ra: `outputs/report.md`, `outputs/savings.png` (waterfall 4 lever),
`outputs/focus_export.csv`.

**Các file đã sửa/thêm cho phần mở rộng:** `finops/pricing.py`, `finops/report.py`,
`missions/m1_efficiency_audit.py`, `missions/m2_inference_levers.py`,
`missions/m3_purchasing.py`, `missions/m5_report.py`, `missions/m6_carbon_scheduling.py`
(mới), `missions/run_all.py`, `missions/_common.py`, `tests/test_extensions.py` (mới).
**Không sửa:** `verify.py`, `data/generate.py`, và toàn bộ 5 file test gốc trong `tests/`.

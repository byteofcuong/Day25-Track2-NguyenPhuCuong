# NimbusAI — GPU Cost Optimization Report

**Period:** monthly  
**Baseline spend:** $27,133  
**Optimized spend:** $15,140  
**Projected savings:** $11,993  (**44%**)

## Unit economics — the number that matters

`$/GPU-hr` says what you pay. `$/1M-token` says what you got for it.

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| $/1M-token | $6.488 | $1.139 | **-82.5%** |
| Inference spend / day | $48.87 | $8.58 | -$40.29 |
| Tokens served / day | 7,533,027 | 7,533,027 | unchanged |

Same tokens out the door, a fifth of the bill — which is the point: the
savings come from *how* the tokens are served, not from serving fewer.

## Savings by lever

| Lever | Savings (USD) | % of baseline | How |
|---|---:|---:|---|
| Inference (cascade/cache/batch) | $1,209 | 4.5% | $/1M-token $6.488 -> $1.139 (-82.5%) |
| Purchasing (spot/reserved) | $9,788 | 36.1% | 5 jobs to spot, 3 to reserved, priced against all four tiers |
| Right-size util-lies | $396 | 1.5% | measured fit, not a tier-down guess (naive map claimed $655) |
| Kill idle GPUs | $600 | 2.2% | 8 idle GPU-hours/day still billed |

## Sustainability

- Energy per query: 0.24 Wh
- Carbon per query: 0.091 gCO2e
- Lowest-carbon region: europe-north1
- Fleet grid draw: 5,895 kWh/month, of which 4,227 kWh (72%) is interruptible and therefore movable
- Moving that work us-east-1 -> europe-north1 avoids 1,479 kg CO2e/month (92% less) and cuts the electricity bill by $127/month
- Cheapest grid is us-east-wa ($0.055/kWh) and the best cost/carbon balance is us-east-wa - cleanest and cheapest are not the same region, so say which one you optimised for
- Reasoning traffic is 8.4% of requests but 94.0% of inference energy (11,319 gCO2e/day)

### Region comparison (movable / interruptible workloads only)

| Region | $/kWh | gCO2/kWh | Electricity $/mo | tCO2e/mo | RTT ms |
|---|---:|---:|---:|---:|---:|
| us-east-wa | 0.055 | 90 | $232 | 0.38 | 60 |
| us-west-2 | 0.070 | 120 | $296 | 0.51 | 70 |
| europe-north1 | 0.090 | 30 | $380 | 0.13 | 110 |
| us-east-1 | 0.120 | 380 | $507 | 1.61 | 15 |
| europe-central2 | 0.180 | 660 | $761 | 2.79 | 120 |

## Phân tích — vì sao GPU-Util 98% vẫn là tiền vứt đi

`gpu-h100-4` báo **98.2% GPU-Util** nhưng **MFU chỉ 0.194** và
**MBU 0.207**. Đây không phải nghịch lý — đó là hai phép đo khác nhau:

- `nvidia-smi` trả về **phần trăm khoảng thời gian lấy mẫu có ít nhất một kernel đang
  chạy**. Nó là đồng hồ *bận/không bận*, độ phân giải nhị phân, không nhìn vào bên
  trong SM. Một kernel đang stall chờ HBM vẫn được đếm là "bận".
- **MFU** so FLOPs thực sự thực hiện với FLOPs đỉnh. **MBU** làm điều tương tự với băng
  thông HBM. Đây mới là thứ đo *công việc* nhận được.

Cơ chế tạo ra khoảng cách đó, theo đúng thứ tự cần điều tra:
1. **Memory stall.** Cột roofline trong M1 cho thấy GPU này chạy ở
   245.4 FLOP/byte, dưới ridge point ~295.5 FLOP/byte của
   H100 → **memory-bound**. Tensor core
   đứng chờ dữ liệu; đồng hồ vẫn "bận".
2. **Kernel launch overhead.** Hàng nghìn kernel nhỏ, mỗi cái vài chục micro-giây:
   GPU-Util gần 100% trong khi phần lớn thời gian là launch + đồng bộ.
3. **Batch quá nhỏ / padding.** Batch nhỏ không lấp đầy tensor core; token padding
   tiêu FLOPs cho dữ liệu vô nghĩa.

**Quy ra tiền.** H100 on-demand $2.50/giờ →
**$1,800/tháng** cho một GPU. Ở MBU 0.207 so với mục tiêu
0.60 của một serving stack được tune, **$1,179/tháng** là tiền
trả cho băng thông không bao giờ được dùng. Cộng cả 2 GPU bị flag:
**$1,537/tháng**.

Con số đó **không** nằm trong bảng lever phía trên, và đó là chủ ý: nó không phải thứ
mua được bằng một lệnh CLI. Muốn thu về phải sửa phần mềm — tăng batch size, bật
continuous batching, hợp nhất kernel, kiểm tra lại chiến lược phân mảnh KV-cache. Bảng
lever chỉ ghi những khoản có thể thực hiện trong sprint này.

> **Vì sao điều này quan trọng hơn nó có vẻ:** nếu đội SRE chỉ theo dõi GPU-Util,
> `gpu-h100-4` trông giống GPU *khỏe nhất* trong fleet (98.2% — cao nhất) và sẽ
> là ứng viên cuối cùng bị đụng tới. Dashboard đang xếp hạng ngược.

## Hành động, xếp theo ROI

Xếp theo **ROI = tiền tiết kiệm / công sức bỏ ra**, không theo độ lớn tuyệt đối.

| # | Hành động | $/tháng | Công sức | Rủi ro | Khi nào |
|---|---|---:|---|---|---|
| 1 | **Tắt GPU idle** — 8 GPU-giờ/ngày đang chạy không mà vẫn bị tính tiền | $600 | 1 cron job + auto-suspend | Gần như không | Hôm nay |
| 2 | **Đổi purchasing tier** — 5 job interruptible sang spot, 3 job serving sang reserved-3yr | $9,788 | Vài ngày: phải có checkpoint đáng tin cậy trước | Spot bị thu hồi; cam kết 3 năm bị kẹt nếu workload chết | Tuần này (checkpoint), tháng này (ký reserved) |
| 3 | **Cascade routing** — một mình nó cắt 77% hóa đơn inference | $1,122 | Cần eval harness để chứng minh model nhỏ đủ dùng | **Chất lượng giảm** — rủi ro lớn nhất trong danh sách | Sau khi có eval offline |
| 4 | **Right-size GPU bị util-lie** | $396 | Migration + retest | Sai kích cỡ → thêm replica → $/1M-token tăng | Tháng này |
| 5 | **Batch API cho traffic không real-time** | $54 | Thấp | Latency (không dùng cho chat) | Tuần này |
| 6 | **Prompt caching** | $33 | Thấp | Không | Tuần này, nhưng xem lưu ý dưới |
| 7 | **Reasoning budget** (chính sách B) | $28 | Thấp | Câu trả lời ngắn hơn cho task khó | Tháng này |

**Ba điều bảng này nói mà tổng số không nói:**

1. **Lever không cộng dồn — thứ tự quyết định.** Cascade một mình đã ăn hết phần lớn
   hóa đơn inference, nên cache ($33) và batch ($54) chỉ còn
   tác dụng lên phần thừa. Nếu bật batch trước rồi mới cascade, con số quy cho từng
   lever sẽ đảo ngược hoàn toàn. Mọi "lever này tiết kiệm X%" đều phải kèm thứ tự áp dụng.
2. **Việc rẻ nhất lại có ROI cao nhất.** Tắt GPU idle mang về $600/tháng
   với một cron job. Cascade mang về $1,122/tháng nhưng phải đánh đổi chất
   lượng và cần cả một eval harness. Làm việc số 1 trước, không phải việc to nhất.
3. **Purchasing áp đảo mọi thứ khác** ($9,788/tháng,
   82% tổng tiết kiệm)
   — vì fleet training mới là nơi tiền thật sự chảy đi, còn hóa đơn API inference chỉ là
   $1,466/tháng. Đừng tối ưu chỗ dễ đo thay vì chỗ tốn tiền.

## Tính bền vững — carbon và tiền điện là cùng một quyết định

**Carbon và tiền điện là cùng một quyết định, không phải hai.** Bảng vùng phía trên
xếp theo điểm cân bằng: `us-east-wa` vừa rẻ nhất
($0.055/kWh) vừa gần như sạch nhất (90 g/kWh),
trong khi `us-east-1` — nơi fleet đang chạy — đắt hơn
($0.120/kWh) **và** bẩn hơn gấp
4.2 lần. Đây không phải đánh đổi;
đây là một quyết định triển khai đã cũ chưa ai xem lại.

- Fleet tiêu **5,895 kWh/tháng**; **4,227 kWh
  (72%)** thuộc job `interruptible=1` → di chuyển được ngay.
- Chuyển sang `europe-north1`: **−1,479 kg CO2e/tháng**
  (92%) và **−$127/tháng** tiền điện.
- Chuyển sang `us-east-wa`: rẻ hơn nữa
  ($275/tháng) nhưng chỉ giảm được
  1,226 kg thay vì 1,479 kg.

**Vùng nào "tối ưu" phụ thuộc công ty đang tối ưu cái gì** — và latency là ràng buộc
quyết định, không phải sở thích: `europe-north1` xa user US-East thêm
95ms. Con số đó giết chết trải nghiệm chat
nhưng hoàn toàn vô nghĩa với một job training chạy đêm. Đó chính xác là lý do tập
"di chuyển được" trùng khít với tập "interruptible": **serving đứng yên, training đuổi
theo lưới điện sạch.**

**Reasoning là quả bom năng lượng, không phải quả bom chi phí.** Nó chiếm
8.4% số request và 16.3% chi phí — nhưng
**94.0% tổng năng lượng inference** (11,319 gCO2e/ngày,
$3.57/ngày tiền điện). Mỗi request reasoning tốn
~173× một request thường. Nếu chỉ nhìn hóa đơn API
thì reasoning trông vô hại; nhìn vào đồng hồ điện thì nó là thứ tốn nhất trong hệ thống.

## Phần mở rộng Your Turn — kết quả đo được

Năm phần mở rộng, mỗi phần có số đo trước/sau. Chi tiết đầy đủ ở `WRITEUP.md`.

**1 — `recommend_tier()` định giá thay vì đoán.** Policy cũ giả định flat 45% discount
cho mọi GPU, bỏ qua interruption rate, và tính reserved theo *giờ chạy*. Policy v2 định
giá cả 4 phương án với giá thật rồi lấy argmin, và tính reserved đúng bản chất **24/7**.
Kết quả: savings **39.1% → 38.1%**. Con số
*giảm* — và đó mới là điểm đúng: khoản chênh
$252/tháng mà policy cũ tuyên bố
là tiết kiệm ảo, sinh ra từ việc tính reserved theo giờ chạy thay vì theo cam kết 24/7.
Phát hiện phụ: với `job-train-llm` (duty 83%, tưởng đủ cao để
reserved), spot vẫn rẻ hơn — $7,524 so với
$8,064 — vì H100 chỉ bị thu hồi
3%/giờ trong khi điểm hòa vốn là
127%/giờ. Reserved 1 năm **không bao giờ** được chọn
trong catalog này: discount 1yr quá mỏng so với break-even duty của chính nó.

**2 — Right-sizing theo MBU.** Chọn GPU theo `$/TB-s` và `$/GB-VRAM` thay vì `$/GPU-hr`,
với hai ràng buộc vật lý đo từ telemetry (p95 VRAM, băng thông đạt được ở MBU
0.60). Kết quả: **$2,376/tháng** trên
6 GPU. Quan trọng hơn con số: heuristic "hạ một tier" của lab sẽ đẩy
`gpu-h100-4` sang A100 và **hỏng workload** — yêu cầu đo được là
489 TFLOPs còn A100 chỉ có
312 TFLOPs. Đó là lý do bảng lever dùng số đo được
($396) thay vì $655 mà heuristic tuyên bố.

**3 — `cache_is_worth_it()`.** Điểm hòa vốn là **0.278 lần đọc
lại mỗi prefix trong mỗi TTL 5 phút** (write premium 1.25×, read discount 90%). Đo trên
`token_usage.csv`: 4 nhóm có tag đầy đủ đều vượt ngưỡng (0.84–1.70 reads), nhưng
**4 nhóm untagged thì không** — chúng quá thưa để prefix
sống qua TTL. Cache bị tắt cho các nhóm đó, savings inference
82.6% → 82.5% ($0.10/ngày
mà một chính sách "cache tất cả" tuyên bố nhưng không thật sự kiếm được).
Đây là mối nối trực tiếp sang M4:
**traffic không có tag không chỉ khó chargeback, nó còn đắt hơn thật.**

**4 — Reasoning budget.** 8.4% traffic → 16.3% chi phí →
**94.0% năng lượng**. Hai chính sách được định giá: cap reasoning xuống
5% traffic (−$0.47/ngày,
−11,979 Wh/ngày) hoặc giữ nguyên số request nhưng cắt thinking
budget 6× → 2× (−$0.93/ngày,
−19,858 Wh/ngày). Chính sách B thắng: tiết kiệm gấp đôi mà không
từ chối request nào.

**5 — Carbon-aware scheduling.** 72% năng lượng fleet nằm ở job
interruptible. Chuyển sang `europe-north1`: **−1,479 kg
CO2e/tháng** và **−$127/tháng**. Bảng 5 vùng + cột latency ở
phần Sustainability phía trên.

## Giả định và cảnh báo

**Điều báo cáo này không nói.**

1. **Hai mô hình năng lượng, không được cộng vào nhau.** Phần Sustainability dùng
   `wh_per_query` (mô hình per-query của deck) cho inference, còn M6 dùng
   watt × GPU-giờ cho fleet. Chúng đo hai thứ khác nhau bằng hai phương pháp khác nhau;
   5,895 kWh/tháng và 31,675 Wh/ngày **không**
   phải hai phần của cùng một tổng.
2. **Baseline không bao gồm fleet telemetry.** `Baseline spend` =
   chi phí API inference ($1,466) + chi phí GPU workload
   on-demand ($25,667). Hai lever `Right-size util-lies` và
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
5. **Tag coverage 92% là điều kiện đủ để chargeback, không phải để
   yên tâm.** 8% chi phí vẫn không quy được về team —
   và như phần mở rộng 3 cho thấy, chính phần untagged đó cũng là phần không hưởng được
   cache. Sửa tagging là việc trả về lợi ích kép.

_Figures are June-2026 as-of snapshots; re-baseline before acting._
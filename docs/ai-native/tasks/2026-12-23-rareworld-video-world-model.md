# RareWorld: video world model cho rare event, task report (AI Work Method)

Ngày: 2026-12-23 · Chủ việc: người dùng · Phạm vi: dữ liệu video + model + train một lệnh + đánh giá, **dừng trước lần train GPU**.

## TIP

```text
ID / Chủ việc:        RAREWORLD / người dùng
Mục tiêu:             Video world model của riêng dự án: từ một khung đầu + lệnh robot (+ tín hiệu sự kiện) sinh ra video tương lai, kiểm được
                      bằng sự thật MuJoCo; đo xem các bộ tăng tốc kiểu DiCache / WorldCache (theo RoboWorM) có làm hỏng vật lý hiếm không.
Input / Scope:        Generator và policy đã train của campaign_6989f29631; 3D lab (docs/lab3d) làm renderer; RoboWorM làm tham chiếu.
Đầu ra / Nơi lưu:     raresimdiff/src/raresimdiff/worldmodel/, scripts/render_worldmodel_data.js, run_worldmodel_once.sh,
                      configs/worldmodel_4090.yaml, docs/WORLD_MODEL.md, dữ liệu data/worldmodel_v1 (không nằm trong git của nhánh code).
Giới hạn:             Không tự train GPU; không push khi chưa duyệt; không bịa số đo GPU.
Được tự làm:          Kích thước model, độ phân giải, số clip, cách chia tập, chỉ số đánh giá.
Cần chủ việc quyết:   Push code + dữ liệu video lên GitHub; thuê GPU; chạy lần train duy nhất.
Giả định:             Máy thuê là RTX 4090 24 GB, có internet, từ 8 CPU core, 16 GB RAM, 30 GB đĩa trống.
```

## Tiêu chí nghiệm thu (AC)

| AC | Tiêu chí quan sát được | Cách kiểm |
|---|---|---|
| AC-01 | Video khớp lệnh, robot, vật thể theo từng khung | phát lại lệnh trong MuJoCo; bám ảnh độc lập so với toạ độ chiếu; camera Python = camera render |
| AC-02 | Không kịch bản nào nằm ở hai tập train / val / test | hash theo kịch bản, đếm trên toàn bộ index |
| AC-03 | Bộ chấm bắt được lỗi cài sẵn: khớp bị giãn, robot giật, vật nhảy chỗ hoặc lơ lửng | test tự động |
| AC-04 | Báo sai trên vật lý thật khoảng 5 % ở tập test | hàng `real video` trong báo cáo đánh giá |
| AC-05 | Toàn bộ pipeline đo tốc độ → mã hoá → train → sinh → chấm → báo cáo chạy được với model tí hon trên CPU | test tự động |
| AC-06 | Trước khi train: tự đo tốc độ trên GPU thật, in giờ xong, dừng nếu quá chậm | test tự động (nhánh từ chối) + chạy trên GPU |

## TIP bổ sung: data gấp 5 và 5 loại sự kiện mới (chủ việc chốt cùng ngày)

```text
Mục tiêu:      28.000 clip (14.000 kịch bản), 10 loại tình huống; thêm người cắt ngang, cửa đóng, sàn ướt, lệnh trễ, kẹt khớp.
Giới hạn:      5.600 clip cũ và tập test cũ giữ nguyên từng byte; không train GPU.
Được tự làm:   Quy tắc của từng sự kiện, số lượng từng loại, góc máy, hình vẽ.
Cần chủ việc:  Duyệt push khoảng 2,8 GB video (lần duyệt trước là 0,55 GB); thuê GPU.
```

| AC | Tiêu chí quan sát được | Cách kiểm |
|---|---|---|
| AC-07 | Sự kiện mới đổi chuyển động thật trong MuJoCo, và chỉ từ lúc nó xảy ra | phản chứng: cùng cảnh, cùng lệnh, tắt sự kiện |
| AC-08 | Hình đúng vị trí người, cửa, vũng nước; clip loại cũ vẽ ra không đổi | bám ảnh, xem ảnh, so byte file mp4 |
| AC-09 | Không kịch bản nào ở hai tập; kịch bản train mới không trùng test cũ | đếm trên index, khoảng cách tham số gần nhất |

Kết quả: **AC-07 PASS** (12 test, có phản chứng). **AC-08 PASS**: trên mẫu, 2 clip cũ giống hệt từng byte;
trên dữ liệu đã render, shard 010, 011, 020, 112 đến 114: robot lệch 0,19 đến 0,29 px, người 0,51 px, cửa 0,34 px, xe đẩy 0,14 đến 0,31 px, trễ không quá 0,12 khung;
shard 240, 390, 520, 540 (robot và vật cản gộp chung, 948 điểm): lệch 0,21 đến 0,27 px, trễ không quá 0,05 khung. **AC-09 PASS**: 14.000 kịch bản, 0 ở hai tập, 112 shard cũ khớp SHA-256; 13/349 kịch bản test có hàng xóm train gần hơn 0,1, hầu hết là hành lang trống.

## TIP bổ sung: hai ứng dụng cho robot (chủ việc chốt cùng ngày)

```text
Mục tiêu:      Dùng chính model sẽ train để (1) phát hiện sự cố khi robot chạy, (2) chọn lệnh an toàn bằng cách tưởng tượng kết quả.
Giới hạn:      Không train thêm; chỉ là phép thử trong mô phỏng; không thay thế cảm biến an toàn.
```

| AC | Tiêu chí quan sát được | Cách kiểm | Kết quả |
|---|---|---|---|
| AC-10 | Bộ giám sát không dùng thông tin tương lai; ngưỡng chỉ lấy từ clip val bình thường | `test_monitor_predictions_use_only_earlier_frames`; đọc `run_monitor` | PASS |
| AC-11 | Có đối thủ công bằng: encoder, tư thế thật, đổi khung hình; ngoại suy vận tốc, luôn đi, luôn dừng, bộ điều khiển kịch bản | bảng trong báo cáo tự sinh | PASS phần code |
| AC-12 | Nếu tưởng tượng hoàn hảo thì chọn lệnh gần bằng lựa chọn tốt nhất khi biết trước | `test_perfect_imagination_reaches_the_best_choice` | PASS |
| AC-13 | Model đã train thắng đối thủ ở vật trượt và sàn ướt | chạy trên GPU | NOT_CHECKED |

Số đo sơ bộ của đối thủ trên mẫu nhỏ (chưa có world model): encoder phát hiện lệnh trễ 18/18, kẹt khớp 17/20, sàn ướt 13/20 (trễ khoảng 1 s), vật trượt khoảng 2 %.

## Quyết định đã đưa ra

| Quyết định | Lý do |
|---|---|
| Hướng B: train world model nhỏ của riêng mình thay vì chạy RoboWorM trên model lớn | RoboWorM đo và tăng tốc world model có sẵn, không sinh dữ liệu. Đính chính: LoRA cho model cỡ 1,3 tỷ tham số vẫn vừa 24 GB; lý do chọn model nhỏ là thời gian train, sinh theo lệnh từng đoạn và chạy nhẹ |
| 2.800 kịch bản × 2 clip cùng khung đầu, khác lệnh | buộc model phải đọc lệnh; dùng để đo "video có theo lệnh không" |
| Ẩn tín hiệu sự kiện ở 25 % cửa sổ train | một lần train trả lời được cả hai câu hỏi "có sự kiện" và "chỉ có lệnh" |
| Độ dài train = ngân sách giờ, quy ra số bước sau khi đo GPU thật | chỉ có một lần train, không được vượt giờ dự kiến |
| Chọn trọng số theo val loss thấp nhất | lần train trước bị overfit sau bước 6.000 |
| Bỏ đoán độ sâu trong bộ đọc, giải tư thế robot từ 8 điểm ảnh; đưa khung đầu có đánh dấu vật vào bộ đọc | phép thử CPU cho thấy cách ban đầu sai 353 mm với vật thể (xem dưới) |
| Bố cục cảnh của sự kiện mới lấy từ generator, bản thân sự kiện tạo bằng quy tắc | generator chưa từng học các loại này; tài liệu phải nói rõ, không gán công cho mô hình diffusion |
| Kịch bản thêm của loại cũ chỉ vào tập train; loại mới có val / test riêng (2 % / 3,5 %) | giữ test cũ so sánh được, mà vẫn chấm được loại mới |
| Cảnh cửa đóng được quay chéo theo hành lang | nhìn ngang thì cánh cửa chỉ còn là một đường kẻ |
| DiCache / WorldCache viết lại từ adapter của RoboWorM (Apache-2.0), không chép repo gốc | repo gốc của hai phương pháp không ghi giấy phép |

## Phép thử trên CPU (không phải kết quả chất lượng)

| Phép thử | Kết quả |
|---|---|
| Model 3,0 M tham số học thuộc 2 clip cùng khung đầu, khác lệnh (2.355 bước, 22 phút) | sai số latent so với clip đúng 0,045 và 0,008; so với clip kia 0,40; đứng yên 0,33 và 0,40 |
| Bộ đọc bản đầu (đoán độ sâu), 40 clip chưa thấy | robot 57 / 118 mm (gắp / di chuyển), vật 353 mm, xe đẩy 315 mm |
| Bộ đọc bản dùng, cùng 40 clip, mạng hẹp 1/4, 10 phút | robot 21 / 18 mm, vật trung vị 11 mm (trung bình 61), xe đẩy 37 mm; "vật kết thúc đúng chỗ" mới đọc đúng 67 % |

Điểm cần theo dõi: tỉ lệ 67 % là trần của chỉ số "vật kết thúc đúng chỗ" nếu bộ đọc không khá hơn. Bản chính thức train với số ảnh gấp khoảng 33 lần;
hàng `real video` trong báo cáo cho biết trần thật.

## Báo cáo bàn giao (tự kiểm, chưa có kiểm độc lập)

**Trạng thái: PARTIAL.** Code, test và dữ liệu xong; chưa có lần train nào trên GPU nên chưa có kết quả chất lượng.

Dữ liệu cuối: 560 / 560 shard, 28.000 clip, 2.037.242 khung hình, video 2,5 GB, ở nhánh `wm-data`. Mọi clip đã được giải mã và đếm khung: tổng số khung bằng đúng
số trong `index.json`, không clip nào lỗi. `SHA256SUMS` có 1.121 tệp.

| AC | Kết quả | Evidence |
|---|---|---|
| AC-01 | PASS trên mẫu clip | phát lại lệnh trong MuJoCo khớp trạng thái (2e-3); bám ảnh độc lập 39 clip, 612 điểm: lệch 0,37 px và 0,02 khung; cố tình dịch 1 khung thì đo ra 1,05 |
| AC-02 | PASS | 28.000 clip, 14.000 kịch bản, 0 kịch bản nằm ở hai tập (train 26.892, val 410, test 698 clip) |
| AC-03 | PASS | `test_audit_catches_injected_faults`, `test_object_report_sees_teleport_floating_and_vanishing` |
| AC-04 | NOT_CHECKED | cần bộ đọc chính thức train trên GPU; phép thử nhỏ (20 clip hiệu chuẩn) báo sai 10 đến 19 %, mẫu quá ít để kết luận |
| AC-05 | PASS | `test_pipeline_end_to_end`, `test_interrupted_training_continues_identically` (nối tiếp giống hệt từng bit) |
| AC-06 | PASS phần CPU | `test_plan_refuses_a_gpu_that_is_too_slow`; nhánh CUDA (bf16, torch.compile, đo VRAM) NOT_CHECKED vì máy này không có GPU |

Kiểm đã chạy: 103 test (62 test cũ + 41 test của phần mới); 9 kiểm tra giao diện trang 3D lab sau khi sửa `lab.js`.

Thời gian train: **ước tính, chưa đo**. Một bước train cần 28,2 TFLOP (đếm bằng `FlopCounterMode`). Nếu RTX 4090 đạt 40 đến 80 TFLOPS thực tế thì
mỗi bước mất 0,35 đến 0,71 giây; ngân sách train tối đa 10 giờ, cộng chuẩn bị và đánh giá khoảng 2 đến 3 giờ. Số đo thật do
`run_worldmodel_once.sh --estimate-only` in ra trên máy thuê trước khi train.

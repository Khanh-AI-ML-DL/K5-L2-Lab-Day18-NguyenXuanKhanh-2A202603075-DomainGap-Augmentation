# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603075
Link fork GitHub:https://github.com/Khanh-AI-ML-DL/K5-L2-Lab-Day18-NguyenXuanKhanh-2A202603075-DomainGap-Augmentation.git
Nơi train và thiết bị (CPU/GPU): CPU mac airM4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà toàn bộ 24 ảnh thật tập kiểm tra (`test_real`) và 30 ảnh thật tập huấn luyện (`real_train`), kết quả từ lệnh `python scripts/lab.py labels` (chỉ tính các box có diện tích từ 12x12 pixel trở lên):
- Tập `test`: 108 `car`, 34 `person` — so với nhãn gán sẵn: **giữ nguyên 140, chỉnh 1, thêm 1, xóa 2**.
- Tập `train`: 139 `car`, 13 `person` — so với nhãn gán sẵn: **giữ nguyên 147, chỉnh 0, thêm 5, xóa 30**.

Nhãn gán sẵn từ YOLO26x gặp các lỗi chính sau:
- **Gán thừa nắp ca-pô thành `car`:** Phần đầu xe gắn camera ở cạnh dưới khung hình liên tục bị gán nhầm thành một hoặc hai box `car` chồng nhau, như trong `r019.jpg`, `r030.jpg` (tập test) và nhiều ảnh tập train (`r045.jpg`, `r047.jpg`, `r050.jpg`, `r058.jpg`, `r062.jpg`, `r064.jpg`). Lỗi này chiếm 2/2 box bị xóa ở tập test và 28/30 box bị xóa ở tập train.
- **Nhầm lớp:** Trong `r030.jpg`, một `person` đứng ở lề phải gần hàng cây bị gán nhầm thành `car`, đã được đổi nhãn lại thành `person`.
- **Bỏ sót và cắt thiếu vật thể ở xa hoặc khuất bóng:** Trong `r011.jpg`, model bỏ sót 1 `person` kích thước nhỏ trên vỉa hè phía trước. Trong `r059.jpg`, model bỏ sót 2 `car` đỗ dưới bóng râm bên phải. Trong `r058.jpg`, cụm người đi bộ sang đường bên phải bị bắt thiếu và có box chỉ ôm phần thân dưới, nên đã xóa box cắt thiếu đó và vẽ lại đủ 3 box `person`.

**Trường hợp khó quyết định:** Trong `r062.jpg`, phía sau bụi cây bên lề phải chỉ lộ ra phần mui và mép cửa kính của một chiếc ô tô đang đỗ (rộng khoảng 62 pixel nhưng chỉ cao khoảng 9 pixel). Đây là tình huống phân vân giữa việc vẽ box sát phần nhìn thấy hay bỏ qua vì vật bị che gần như hoàn toàn và chiều cao phần lộ ra dưới 12 pixel; cuối cùng box gán sẵn này đã được xóa để tránh làm nhiễu mô hình với những mảnh khung xe quá hẹp. Bên cạnh đó, các trường hợp như hai người đang đi xe đạp trên vỉa hè bên phải trong `r011.jpg` cũng được đối chiếu kỹ và giữ nguyên không gán nhãn đúng theo quy tắc bỏ qua người đi xe đạp.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.3
|
| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth 
|---|---:|---:|---:|---:|
| real_only | 57.5 | 65.8 | 49.3 | 90.2 |
| synth_only | 35.5 | 45.5 | 25.5 | 99.8 |

Trên `synth_only`, AP50 trên tập mô phỏng đạt 99.8 nhưng trên 24 ảnh thật chỉ đạt 35.5 (`car`: 45.5, `person`: 25.5), chênh lệch 64.3 điểm AP50 và thấp hơn `real_only` (57.5) là 22.0 điểm; đồng thời Recall trên ảnh thật chỉ đạt 28.9 dù Precision đạt 91.1. Trong `results/synth_only_misses.jpg`, `r028.jpg` bị bỏ sót 16/17 vật (12 `car`, 4 `person`) ở khu vực đỗ xe tối và bóng râm; `r011.jpg` bị bỏ sót 10/11 vật (5 `car`, 5 `person`) gồm xe tải, xe ở xa và toàn bộ người đi bộ trên vỉa hè. Khác biệt chính giữa hai miền dữ liệu là tập mô phỏng có tỉ lệ lớn ảnh ban đêm (224/448), mưa (224/448) và mật độ vật thể thưa (như `train-s-01-0004.jpg`), trong khi ảnh thật chụp ban ngày nắng gắt, tương phản cao và chứa nhiều xe, người ở xa hoặc bị che khuất.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

**Cách lọc và số ảnh mô phỏng:** `thu1` dùng 200 ảnh mô phỏng không lọc (`30+200+0`); `thu2` giảm xuống 100 ảnh không lọc (`30+100+0`). Từ `thu3` đến `thu5`, lọc thủ công bằng `experiments/synth_exclude.txt` theo 3 quy tắc: R1 bỏ ảnh đêm (`night: 0`, do ảnh thật chụp ban ngày và ảnh đêm tối hơn hẳn), R2 bỏ ảnh sương mù (`fog: 0`, do ảnh thật không có sương), R3 ưu tiên ảnh có ô tô (`min_car: 1`, do ảnh thật chủ yếu là ô tô) kết hợp loại ảnh lỗi nhãn — loại 345/448 ảnh, giữ lại 103 ảnh (0 ảnh đêm, 0 ảnh sương, 102/103 ảnh có `car`) và lấy 100 ảnh vào huấn luyện (`thu5` nhân thêm 100 bản sao offline thành `30+100+100`).

Các lượt thử nghiệm (cùng dùng `iterations: 400`, `imgsz: 480`, `freeze: 10`, `real: 1`):

- **`thu1` (`30+200+0`):**
  - *Giả thuyết:* Trộn 200 ảnh mô phỏng với 30 ảnh thật sẽ tăng AP50 trên ảnh thật so với `real_only` (57.5).
  - *Thay đổi:* Thêm `synth.count: 200` vào cấu hình `real_only`, chưa dùng augmentation.
  - *Kết quả:* AP50 thật = **53.0** (`car`: 63.7, `person`: 42.2, Recall: 54.9, Precision: 78.8, AP50 synth: 99.8) — giảm 4.5 điểm so với `real_only`.
  - *Quyết định:* Giảm lượng ảnh mô phỏng xuống 100 ở lượt sau.

- **`thu2` (`30+100+0`):**
  - *Giả thuyết:* Giảm số ảnh mô phỏng từ 200 xuống 100 sẽ cải thiện AP50 trên ảnh thật.
  - *Thay đổi:* Chỉ giảm `synth.count` từ 200 xuống 100 so với `thu1`.
  - *Kết quả:* AP50 thật = **58.9** (`car`: 64.1, `person`: 53.7, Recall: 53.5, Precision: 75.2, AP50 synth: 99.8) — tăng 5.9 điểm so với `thu1` và cao hơn `real_only` 1.4 điểm.
  - *Quyết định:* Giữ mốc 100 ảnh mô phỏng và thử áp dụng bộ lọc `synth_exclude.txt`.

- **`thu3` (`30+100+0`, đã lọc):**
  - *Giả thuyết:* Dùng 100 ảnh mô phỏng đã lọc bỏ ảnh đêm, sương mù và lỗi nhãn sẽ tăng AP50 thật so với `thu2`.
  - *Thay đổi:* Giữ `synth.count: 100`, thêm `exclude: "experiments/synth_exclude.txt"`.
  - *Kết quả:* AP50 thật = **57.3** (`car`: 66.3, `person`: 48.3, Recall: 55.6, Precision: 71.8, AP50 synth: 99.2) — `car` tăng 2.2 điểm nhưng `person` giảm 5.4 điểm, AP50 thật giảm 1.6 điểm so với `thu2`.
  - *Quyết định:* Giữ `thu3` làm mốc và thử riêng augmentation đơn giản `fliplr`.

- **`thu4` (`30+100+0`, `fliplr: 0.5`):**
  - *Giả thuyết:* Thêm lật ngang (`fliplr: 0.5`) giúp tăng AP50 thật so với `thu3`.
  - *Thay đổi:* Chỉ thêm `augment.fliplr: 0.5` so với `thu3`.
  - *Kết quả:* AP50 thật = **60.9** (`car`: 66.9, `person`: 54.9, Recall: 53.5, Precision: 76.8, AP50 synth: 99.0) — tăng 3.6 điểm so với `thu3` và cao hơn `real_only` 3.4 điểm.
  - *Quyết định:* Thử riêng augmentation nâng cao offline trên nền `thu3` để đối chiếu với `thu4`.

- **`thu5` (`30+100+100`, `offline: hist + paste_person`):**
  - *Giả thuyết:* Đổi màu ảnh mô phỏng theo ảnh thật (`style: "hist"`) kết hợp dán thêm tối đa 2 người (`paste_person: 2`) với 1 bản sao mỗi ảnh synth sẽ tăng AP50 thật, nhất là lớp `person`.
  - *Thay đổi:* Bỏ `fliplr`, thêm `offline: {copies: 1, style: "hist", apply_to: "synth", paste_person: 2}` so với `thu3`.
  - *Kết quả:* AP50 thật = **54.8** (`car`: 64.4, `person`: 45.1, Recall: 53.5, Precision: 74.5, AP50 synth: 98.8) — giảm 2.5 điểm so với `thu3` và kém `thu4` 6.1 điểm.
  - *Quyết định:* Không giữ cấu hình `thu5`, chọn `thu4` với AP50 thật cao nhất (60.9).

**Vật thể và box sau biến đổi:** Trong `results/thu4_batch.jpg` (`r059.jpg`, `r046.jpg`, `train-s-03-0029.jpg`, `train-s-03-0019.jpg`), ảnh sau lật ngang giữ nguyên độ rõ của xe và người, box khớp sát viền vật thể. Ngược lại, trong `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` (`train-s-03-0045_c1.jpg`, `train-s-03-0010_c1.jpg`, `train-s-04-0021_c1.jpg`), phép đổi màu `hist` làm nhiều ảnh bị cháy sáng ở bầu trời, mặt đường lóe xanh–trắng và vùng tối bị bệt màu; các `person` dán thêm ở `thu5_augmented.jpg` có kích thước nhỏ và khác tông sáng so với nền, dù tọa độ box trên `train-s-03-0045_c1.jpg` và `train-s-03-0010_c1.jpg` vẫn bám đúng vị trí vật thể.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.5 | 65.8 | 49.3 | 54.9 | 78.8 | 90.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.5 | 45.5 | 25.5 | 28.9 | 91.1 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 60.9 | 66.9 | 54.9 | 53.5 | 76.8 | 99.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.9 | 64.1 | 53.7 | 53.5 | 75.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 57.3 | 66.3 | 48.3 | 55.6 | 71.8 | 99.2 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 54.8 | 64.4 | 45.1 | 53.5 | 74.5 | 98.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.0 | 63.7 | 42.2 | 54.9 | 78.8 | 99.8 |

Cấu hình đã chọn là **`thu4`** (`experiments/thu4.json`: `real: 1`, `synth: {"count": 100, "exclude": "experiments/synth_exclude.txt"}`, `augment: {"fliplr": 0.5}`, `offline: {}`, `iterations: 400`, `imgsz: 480`, `freeze: 10`). Cấu hình này đạt **60.9** AP50 thật (`car`: 66.9, `person`: 54.9, Recall: 53.5, Precision: 76.8, AP50 synth: 99.0), chênh lệch **+3.4 điểm AP50** so với `real_only` (57.5; trong đó `car` tăng +1.1 điểm và `person` tăng +5.6 điểm).

Giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật (`test_real`, gồm 108 `car` và 34 `person`, đánh giá ở `seed = 0`) là kích thước mẫu nhỏ và chỉ dùng một tập kiểm tra lặp lại qua nhiều lượt, nên chênh lệch vài điểm AP50 có thể chịu dao động ngẫu nhiên khi lấy mẫu/huấn luyện và dễ làm cấu hình được chọn khớp riêng với 24 ảnh này mà chưa phản ánh chắc chắn hiệu năng trên tập ảnh thật độc lập khác.

# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho baseline và mọi vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh (3 đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh), tổng 102 box: `car` 83, `truck` 8, `pedestrian` 11. Hai lớp `truck` và `pedestrian` có rất ít box, nên chỉ cần lệch một box là AP đổi nhiều.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng danh sách do `al.py init --seed 42` sinh ra và giữ nguyên, không sửa tay. Lý do: bộ chọn trải đều các đoạn ghi trong pool, gồm 7 đoạn (R01, R02, R03, R07, R08, R09, R10) với 2 đến 3 ảnh mỗi đoạn, nên tập train đầu có nhiều bối cảnh khác nhau (đường cây, giao lộ, đường cao) và các ảnh cùng đoạn cách nhau ít nhất 3 giây. Cách này tránh phải tự chọn thiên vị theo cảm tính.
- **Quy ước tôi tự thêm khi gán nhãn:** theo đúng `docs/GUIDELINE.md`, không thêm quy ước riêng. Các tình huống mơ hồ nhất là xe tải nhỏ so với van (ảnh `d19_024`), xe buýt (bỏ), và người đạp xe (bỏ, ảnh `d19_253`).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.593 | 0.786 | 0.755 | 0.770 | 0.861 | 0.269 | 0.649 |
| round0 | 20 | 0.603 | 0.810 | 0.833 | 0.821 | 0.934 | 0.326 | 0.550 |
| round1 | 35 | 0.632 | 0.788 | 0.873 | 0.828 | 0.936 | 0.397 | 0.563 |
| round2 | 50 | 0.671 | 0.781 | 0.873 | 0.824 | 0.945 | 0.413 | 0.655 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định.

Số lỗi theo lớp (TP / FP / FN trong `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 67 / 8 / 16 | 4 / 11 / 4 | 6 / 2 / 5 |
| round0 | 76 / 10 / 7 | 4 / 8 / 4 | 5 / 2 / 6 |
| round1 | 79 / 16 / 4 | 4 / 4 / 4 | 6 / 4 / 5 |
| round2 | 79 / 18 / 4 | 4 / 4 / 4 | 6 / 3 / 5 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 5 / 1 / 9 / 10 | `d19_288` (0,923, 12 box với độ tin cậy ≥ 0,05), `d19_085` (0,921, 11 box), `d19_167` (0,909). Giả thuyết: đây là các cảnh đông, nhiều xe đỗ sát nhau và xe xa nhỏ, nên model có nhiều box độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 42 / 7 / 1 / 8 / 8 | `d19_107` (0,804), `d19_133` (0,773), `d19_153` (0,766, 11 box). Giả thuyết: cảnh có xe ở khoảng cách trung bình, xe bị che một phần hoặc cùng lúc có `car` và `truck` khó phân biệt. Độ bất định tối đa giảm từ 0,92 xuống 0,80. |

Cả hai vòng tôi duyệt đủ 15/15 ảnh model chọn. Ở vòng 1, model gợi ý 70 box và tôi xóa 10 (khoảng 14%), thêm 9, tức sửa nhiều ở cả hai chiều, nên không thể bỏ qua bước soát.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,593 lên 0,671 (+0,078) khi train trên 50 ảnh. `car` tăng 0,861 → 0,945 (+0,084), `truck` tăng 0,269 → 0,413 (+0,144), `pedestrian` gần như không đổi (0,649 → 0,655). Recall tăng từ 0,755 lên 0,873, còn precision giảm nhẹ từ 0,786 xuống 0,781.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất về AP50, chủ yếu nhờ FP giảm từ 11 xuống 4, trong khi số bỏ sót vẫn là 4 trên 8 box, tức recall không đổi (0,5). Giả thuyết: baseline COCO hay dự đoán nhầm xe thùng hoặc xe buýt thành `truck`, còn nhãn riêng dạy model quy ước của lớp. `pedestrian` kém nhất: AP50 giảm xuống 0,550 ở vòng 0 rồi chỉ về mức baseline ở vòng 2. Giả thuyết: toàn bộ tập train chỉ có 13 box `pedestrian` (6 + 5 + 2), quá ít để học tốt hơn COCO, vốn đã học lớp này từ nhiều dữ liệu.
- **Lỗi theo ID ảnh (model round2):**
  - **Bỏ sót (FN):** `d19_042`, một `truck` ở xa (khoảng 24 × 22 px, tọa độ 294–318, 139–161) bị bỏ sót hoàn toàn. Giả thuyết: vật nhỏ sát ngưỡng 16 px và tập train chỉ có 20 box `truck` nên model chưa học được `truck` ở khoảng cách xa.
  - **Nhận nhầm (FP):** `d19_253`, model dự đoán `pedestrian` độ tin cậy 0,59 ở mép phải ảnh, nơi có người đang đạp xe. Theo guideline, người đạp xe không được gán, nên đây là FP. Giả thuyết: hình dáng người ngồi trên xe đạp gần giống người đi bộ, và tập train có rất ít ví dụ người đạp xe làm mẫu âm. Một ví dụ khác là `d19_184`, nơi một vật trắng lớn ở mép trái (có vẻ là xe buýt) bị dự đoán thành `truck` 0,39, trong khi xe buýt bị bỏ khỏi nhãn.
  - **Nhầm lớp:** `d19_024`, model dự đoán `truck` 0,83 cho một xe trắng dạng thùng, trong khi nhãn test ghi `car`. Tôi nghi đây là trường hợp mơ hồ giữa van và xe tải thùng kín, và nhãn test có thể không nhất quán. Tôi giữ nguyên nhãn test như quy định.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 trải đều, 2 đến 3 ảnh trên mỗi đoạn trong 7 đoạn ghi, trung bình 2,6 box mỗi ảnh (51 box / 20 ảnh). Model chọn dồn vào ít đoạn hơn (vòng 1: 6 ảnh R07, 4 ảnh R03, 2 ảnh R01, 2 ảnh R08, 1 ảnh R09) và ưu tiên cảnh đông hơn, 4,6 box mỗi ảnh ở vòng 1 (69 / 15) và 3,7 ở vòng 2 (55 / 15). Nhờ đó số box `truck` trong tập train tăng nhanh hơn, từ 6 lên 15 sau vòng 1.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Chỉ có 8 box `truck` và 11 box `pedestrian`, nên bỏ sót hay nhận đúng thêm một box thay đổi recall của lớp đó 9 đến 12,5 điểm phần trăm. Vì vậy chênh lệch AP50 từ 0,01 đến 0,05 giữa các vòng chưa đủ để kết luận, và tôi chỉ coi xu hướng chung (mAP50 tăng đều từ 0,593 lên 0,671) là tín hiệu. Test chỉ gồm R04, R05, R06 và không có đoạn nào trùng pool, nên kết quả đo thêm khả năng tổng quát hóa sang đoạn mới, không chỉ khả năng học. Mỗi cấu hình chỉ chạy một seed. Ngoài ra, baseline và vòng 0 train trên GPU (`torch 2.14.1+cu130`), còn vòng 1 và 2 train trên CPU (`torch 2.14.1+cpu`) do Colab hết hạn mức GPU, nên có thể có sai khác nhỏ do ngẫu nhiên giữa các máy.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng sau vòng 2 (50 ảnh train), vì rubric chỉ chấm đến vòng 2. Danh sách vòng 3 đã được sinh (`selections/round3.txt`). Nếu có thêm hai giờ, tôi sẽ gán nhãn vòng 3, chạy thêm vài seed để đo độ dao động, và đặc biệt tìm thêm ảnh có `truck` và `pedestrian` vì hai lớp này ít mẫu nhất, đồng thời rà lại các ca van/xe tải thùng kín trong bộ nhãn để thống nhất quy ước.

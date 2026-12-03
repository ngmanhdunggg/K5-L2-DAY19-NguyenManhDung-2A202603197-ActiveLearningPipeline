# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** yolo26n.pt (COCO), giữ cùng lựa chọn cho cả ba vòng. Cấu hình: 50 epoch, imgsz 640, batch 8, freeze=23, AdamW, lr0=0.001, seed train 19, deterministic=true. Môi trường: Ultralytics 8.4.215, PyTorch 2.14.1+cu130.
- **Bộ test:** 30 ảnh, 100 box: car 84, truck 6, pedestrian 10. Nhãn và SHA-256 được commit tại 8fc44f6 trước khi train. Mã băm test không đổi: e871e3ddbc8259de5304e6bfbf2b05d840ce7dd64c84f17a43aea54bf26bf759.
- **Cách chọn 20 ảnh vòng 0:** dùng lệnh al.py init --seed 42. Công cụ xáo trộn trong từng đoạn ghi và lấy luân phiên, giữ khoảng cách ít nhất 3 giây giữa các ảnh cùng đoạn. R01, R02, R03, R07, R08, R09 có 3 ảnh mỗi đoạn; R10 có 2 ảnh. Giữ nguyên danh sách công cụ tạo để có tập khởi đầu trải trên các đoạn ghi, không dựa vào điểm test. Nhãn vòng 0 có 41 car, 2 truck, 6 pedestrian.
- **Quy ước bổ sung:** không ghi nhận quy ước ngoài docs/GUIDELINE.md. Chỉ gán vật nhận diện được; box ôm phần nhìn thấy và cao ít nhất 16 px trên ảnh 480 × 300. Các box dưới ngưỡng được loại khi soát test. Hai box gần trùng khác lớp ở d19_173.jpg đã được kiểm tra và sửa trước khi import vòng 2.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.536 | 0.765 | 0.750 | 0.758 | 0.838 | 0.181 | 0.589 |
| round0 | 20 | 0.481 | 0.825 | 0.800 | 0.812 | 0.900 | 0.285 | 0.258 |
| round1 | 35 | 0.608 | 0.810 | 0.810 | 0.810 | 0.902 | 0.533 | 0.388 |
| round2 | 50 | 0.559 | 0.790 | 0.830 | 0.810 | 0.909 | 0.272 | 0.497 |

Nguồn: results/*/metrics.json; bảng do lệnh al.py summary tạo. AP50 dùng IoU 0.50; mAP50 là trung bình AP50 của ba lớp có nhãn test. Precision, Recall và F1 dùng ngưỡng confidence 0.25. AP50 xét cả các dự đoán dưới ngưỡng hiển thị này.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và nhận xét |
|---|---:|---|---|
| round1 | 15/15 | 49 / 14 / 0 / 12 / 7 | d19_191.jpg: uncertainty 0.9469, 4 box dự đoán ở confidence từ 0.05. Có khung rơ-moóc phía trước và vùng sáng/tối mạnh; các yếu tố này có thể gây nhầm với xe cần gán. |
| round2 | 15/15 | 46 / 5 / 1 / 2 / 5 | d19_117.jpg: uncertainty 0.9045, 9 box dự đoán ở confidence từ 0.05. Có nhiều xe ở giao lộ, một số xe nhỏ ở xa và vùng bóng râm; đây là giả thuyết về nguyên nhân model phân vân. |

Điểm bất định lấy từ results/round0/scores.csv và results/round1/scores.csv, tương ứng danh sách chọn vòng 1 và 2. Với confidence c, độ bất định box là 1 − |2c − 1|, cao nhất gần c=0.5. Công cụ tổng hợp tối đa ba box bất định nhất, lọc khoảng cách thời gian và ảnh gần trùng. Ảnh có nhiều box không mặc nhiên được chọn. Nhận xét nguyên nhân dựa trên quan sát ảnh, chưa phải kết luận nhân quả từ model.

Sau soát, vòng 1 có 68 car, 3 truck, 4 pedestrian; vòng 2 có 50 car, 1 truck, 3 pedestrian. Tập train tích lũy cuối cùng có 50 ảnh và 178 box: 159 car, 6 truck, 13 pedestrian. Đã duyệt hết danh sách, không import partial. Vòng 3 là tùy chọn, chưa gán hoặc train; vẫn giữ selections/round3.txt và prelabels/round3.xml do vòng 2 sinh ra.

## 4. Phân tích

**So sánh với baseline COCO.** mAP50 lần lượt là 0.536 (baseline), 0.481 (vòng 0), 0.608 (vòng 1), 0.559 (vòng 2). Vòng 2 cao hơn baseline khoảng 0.023, nhưng thấp hơn vòng 1 khoảng 0.048. Thêm ảnh và sửa nhãn không bảo đảm mAP tăng ở mọi vòng. Precision vòng 2 là 0.790, Recall 0.830; baseline tương ứng 0.765 và 0.750.

**Theo lớp.** Từ baseline đến vòng 2, AP50 car tăng 0.838 lên 0.909, truck tăng 0.181 lên 0.272, pedestrian giảm 0.589 xuống 0.497. Truck có mức tăng tuyệt đối lớn nhất so với baseline (khoảng 0.091), nhưng vẫn có AP50 cuối thấp nhất. So với vòng 1, car tăng khoảng 0.006 và pedestrian tăng khoảng 0.110, trong khi truck giảm khoảng 0.262; mức giảm truck làm mAP chung giảm. Train cuối chỉ có 6 box truck, so với 159 car. Mất cân bằng lớp và số mẫu test truck ít là các giả thuyết phù hợp với dao động này, chưa đủ để khẳng định nguyên nhân.

Ở confidence 0.25, vòng 2 có car TP/FP/FN = 77/18/7, truck = 0/0/6 và pedestrian = 6/4/4. Truck vẫn có AP50 khác 0 vì AP50 xét cả confidence dưới 0.25; điều này không mâu thuẫn với TP truck bằng 0 ở ngưỡng hiển thị.

**Ví dụ lỗi theo ID ảnh, vòng 2.** Đối chiếu labels/test.xml và results/round2/test_predictions.csv trên d19_024.jpg:

- Bỏ sót theo lớp: nhãn truck tại (39, 146)–(82, 172) không có dự đoán truck ở confidence từ 0.25. Model dự đoán car tại (39.0, 145.4)–(83.4, 172.9), confidence 0.7863. Đây là bỏ sót truck do nhầm lớp, không phải hoàn toàn không phát hiện vị trí vật.
- Nhận nhầm: chính dự đoán car trên không khớp car nào tại vị trí tương ứng trong nhãn test, nên là FP car. Hai lỗi có thể đến từ cùng một lần nhầm lớp. Xe nằm phía trái và có kích thước nhỏ; thiếu mẫu truck và đặc điểm gần với car là giả thuyết cần kiểm tra thêm. Dự đoán car tại (114.3, 148.5)–(145.8, 169.2), confidence 0.6341, cũng nằm trên một phần vùng nhãn truck lớn hơn.

**Khác biệt cách chọn ảnh.** Vòng 0 dùng seed cố định và phân bổ 20 ảnh trên 7 đoạn ghi; các vòng sau ưu tiên bất định của model rồi lọc trùng. Vòng 1 chọn 15 ảnh trên 4 đoạn (R01: 3, R03: 4, R07: 5, R08: 3). Vòng 2 chọn trên 6 đoạn (R01: 3, R03: 4, R07: 3, R08: 2, R09: 2, R10: 1). Active learning tập trung vào tình huống model chưa chắc chắn, nhưng không tự bảo đảm cân bằng lớp: vòng 2 sau soát chỉ thêm 1 box truck.

## 5. Giới hạn

Bộ test chỉ có 30 ảnh từ ba đoạn ghi, với 84/100 box thuộc car và chỉ 6 truck. Kết quả chưa đại diện cho các điều kiện giao thông, thời tiết hay camera khác. Một vài dự đoán thay đổi có thể làm AP của lớp ít mẫu dao động mạnh. mAP lấy trung bình theo lớp, còn Precision và Recall tổng hợp chịu ảnh hưởng lớn của số lượng car. Nhãn do người gán cũng có thể có sai số; checker xác nhận cấu trúc và tính nhất quán, không chứng minh toàn bộ box đúng về nội dung.

Dừng sau vòng 2 để hoàn thành hai vòng active learning bắt buộc. models/final.pt sao chép đúng model vòng 2 theo yêu cầu vòng cuối đã train; không chọn lại vòng 1 dựa trên điểm test dù vòng 1 có mAP50 cao nhất. SHA-256 final: 12d4fb9c4cf9c3996010d14b4e0a556dbf15b5a72e5fc3a626567f6daff86b3e. Giữ nguyên bộ test, weight khởi tạo và cấu hình khi so sánh.

Nếu có thêm hai giờ, ưu tiên phân tích lỗi truck trên pool, kiểm tra nhãn các lớp ít mẫu và tiếp tục soát danh sách vòng 3 mà model đã chọn. Các thay đổi cấu hình sẽ được tách thành thí nghiệm riêng; không dùng điểm test để chọn cấu hình.

Ghi nhận hỗ trợ: AI hỗ trợ thao tác Git, kiểm tra/import XML, tổng hợp số liệu, đối chiếu dự đoán và soạn báo cáo từ các tệp thực tế. Người học thực hiện gán/soát ảnh và chạy notebook Colab. Các giải thích nguyên nhân lỗi là giả thuyết, chưa được kiểm chứng bằng thí nghiệm bổ sung.

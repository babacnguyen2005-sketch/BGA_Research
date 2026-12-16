# 08. ML Benchmark

## Phạm vi

Đánh giá bốn mô hình KNN, NB, DT và XGB trên
bảy cấp phân loại và sáu panel SNP bằng
Group-aware Cross-validation gồm năm fold.

Các panel tham chiếu: Gabara5, Kidd55, Seldin128.

Các panel AIM: GST, In và MI.

Cấu hình AIM baseline:

- Top 1%.
- Cửa sổ LD 500 kb.
- Ngưỡng r² = 0,5.
- Chiến lược Union.
- Giữ toàn bộ SNP còn lại sau LD pruning.

## Quy mô

- 840 lượt huấn luyện.
- 168 tổ hợp tổng hợp qua năm fold.
- 184.392 lượt dự đoán Out-of-fold.
- 20.184 ô Confusion Matrix OOF.

## Metric

- Accuracy.
- Balanced Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1.

Macro F1 trung bình qua năm fold là metric chính
để so sánh kết quả benchmark.

## Cấu trúc kết quả

| Thư mục | Nội dung | Số bảng |
|---|---|---:|
| 01_Metrics | Metric theo fold và tổng hợp | 2 |
| 02_Confusion_Matrix | Confusion Matrix OOF | 1 |
| 03_So_sanh_hieu_nang | So sánh hiệu năng | 6 |
| 04_So_sanh_thoi_gian | Thời gian train và predict | 7 |
| 05_Thong_ke_SNP | SNP được DT và XGB sử dụng | 2 |

File tong_hop_quy_mo_ml.csv tổng hợp quy mô
và các kết quả kiểm chứng của Phần 8.

## Lưu ý

- Không sử dụng tập Test.
- Không tuning hyperparameter.
- Không thực hiện Scaling.
- Không thực hiện Feature Selection bổ sung.
- Missing genotype được xử lý bằng giá trị mode
  tính trên training tương ứng của từng fold.
- NaN ở các thuộc tính riêng của mô hình
  biểu thị thuộc tính không áp dụng.
- Các mô hình phân loại nội bộ superpopulation
  được đánh giá có điều kiện theo nhãn superpopulation thật.
- Kết quả nội bộ chưa phải kết quả Hierarchical Classification.
- Metric trung bình qua năm fold và metric OOF
  là hai cách tổng hợp khác nhau.
- Độ lệch chuẩn qua năm fold là thống kê mô tả,
  không phải khoảng tin cậy.
- Các panel AIM và panel tham chiếu có kích thước khác nhau.
- So sánh AIM và Reference chưa chứng minh ưu thế
  ở cùng kích thước panel hoặc ý nghĩa thống kê.
- Thời gian báo cáo chỉ gồm train và predict,
  không phải toàn bộ thời gian chạy pipeline.
- SNP được DT và XGB sử dụng không phải panel
  Feature Selection đã được tối ưu và kiểm chứng.
- Không sử dụng giao hoặc hợp SNP giữa các fold
  làm panel chung để đánh giá cross-validation.
- Cross-validation là đánh giá phát triển.
- Chưa lựa chọn model, AIM, LD, Feature Selection
  hoặc kích thước panel tối ưu cuối cùng.
- Không công bố dự đoán theo từng SampleID.
- Các bảng nguồn được sao chép nguyên trạng.
- Script tổng hợp được chạy từ dự án gốc.
  Bộ GitHub không chứa toàn bộ dữ liệu trung gian.

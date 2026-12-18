# Đánh giá baseline Machine Learning

Phần 8 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Đánh giá KNN, Naive Bayes, Decision Tree và XGBoost trên 7 cấp, 6 panel (Gabara5, Kidd55, Seldin128, GST, In, MI), 5 fold theo nhóm. Panel AIM baseline dùng Top 1%, LD 500 kb/r²=0,5, Union và toàn bộ SNP sau pruning. Imputation mode học từ training của từng fold. Macro F1 trung bình 5 fold là chỉ số chính, kèm Accuracy, Balanced Accuracy, Macro Precision và Macro Recall.

| Chỉ tiêu | Kết quả |
| --- | --- |
| Lượt huấn luyện | 840 |
| Tổ hợp tổng hợp | 168 |
| Lượt dự đoán OOF | 184.392 |
| So sánh AIM với tham chiếu | 252 |
| AIM có Macro F1 cao hơn | 245 |
| Checkpoint đã kiểm toán | 845 |
| Tệp đã kiểm toán | 4.719 |

Kết quả baseline đứng đầu theo từng cấp (trong các cấu hình đã khảo sát, nếu đồng điểm hiển thị một dòng theo thứ tự bảng nguồn):

| Cấp | Model | Panel | SNP TB | Macro F1 CV |
| --- | --- | --- | --- | --- |
| 5 | NB | GST | 50327,8 | 0,987341 |
| 26 | NB | GST | 47025,8 | 0,678287 |
| AFR | XGB | MI | 103702,2 | 0,653354 |
| AMR | KNN | MI | 36587,4 | 0,881451 |
| EAS | NB | In | 65314,4 | 0,820926 |
| EUR | NB | GST | 67145,2 | 0,701422 |
| SAS | NB | MI | 88316,6 | 0,866065 |

## Kết luận

AIM cao hơn panel tham chiếu trong 245/252 phép so sánh mô tả. Các panel baseline có kích thước khác nhau và chưa tune hyperparameter. Các model local được đánh giá theo superpopulation thật, nên hiệu năng local chưa đại diện cho routing phân cấp end-to-end. Hậu kiểm tuning NB và so sánh giới hạn SNP nằm trong báo cáo bổ sung.

## Bảng và mã đối chiếu

- [Quy mô benchmark](../../results/08_ML_Benchmark/tong_hop_quy_mo_ml.csv)
- [Metric tổng hợp](../../data/processed/ml_benchmark/tong_hop/tat_ca_model/tong_hop_5_fold.csv)
- [Metric theo fold](../../data/processed/ml_benchmark/tong_hop/tat_ca_model/metrics_theo_fold.csv)
- [Mã benchmark](../../scripts/12_ml_benchmark)

# Kết quả tối ưu panel AIM-SNP

21 cấu hình được khảo sát với 5 giá trị alpha (0,1; 0,3; 1; 3; 10) và hai kiểu prior (theo tần suất lớp và uniform). Tổng cộng 210 cấu hình siêu tham số, 35 tổ hợp fold × cấp, 7.350 lượt fit/evaluation Naive Bayes. Kết quả alpha=1, prior tần suất đã được kiểm chứng khớp bảng 9.4 trên từng cấp với sai số tối đa 10⁻¹².

| Thông số | Giá trị |
|---|---|
| Phương pháp AIM | GST |
| Top AIM | 0,5% |
| LD | 500 kb, r² = 0,5 |
| Chiến lược | Top riêng |
| Feature Selection | ANOVA_XGB_gain |
| SNP | 1.000 |
| Mô hình | Categorical Naive Bayes |
| Alpha | 0,3 |
| Prior | Tần suất lớp từ Train |
| Macro F1 trung bình | 0,761621 |
| Macro F1 cấp thấp nhất | 0,633759 |
| Jaccard panel trung bình | 0,187143 |

Alpha mặc định 1 trên chính cấu hình này đạt 0,754325 Macro F1, thấp hơn 0,007296. Tập Pareto có 50 cấu hình trong số 210. Tiêu chí lựa chọn lấy K nhỏ nhất trong biên giảm 0,005 Macro F1, ưu tiên F1 cấp thấp nhất và Jaccard. Phương án được chọn đồng thời có Macro F1 cao nhất theo lưới này và thuộc Pareto.

Mức Jaccard thấp cho thấy nhiều SNP được thay thế giữa các fold. Mô hình triển khai dùng panel đồng thuận từ các panel Training fold, ưu tiên SNP xuất hiện nhiều fold hơn, xử lý đồng hạng bằng VariantID. Mô hình cuối trên toàn bộ Train dùng panel đồng thuận này. Điểm CV phản ánh panel riêng của từng fold, cần đối chiếu thêm hiệu năng của panel triển khai. Lưới phát triển dùng chung các fold. KNN, DT, XGB được đối chiếu ở mốc 500 SNP trong kết quả đã lưu; vòng tuning này tập trung Naive Bayes vì dẫn đầu ở các mốc đó.

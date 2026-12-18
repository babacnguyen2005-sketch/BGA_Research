# Khảo sát kích thước panel

Tổng hợp lại lưới kết quả đã kiểm chứng trên 7 cấp và 5 fold. Bảng dưới lấy cấu hình tốt nhất với Naive Bayes và ANOVA_XGB_gain ở từng số SNP.

| K | Macro F1 trung bình | AIM dẫn đầu |
|---:|---:|---|
| 50 | 0,591387 | MI |
| 100 | 0,642562 | MI |
| 200 | 0,686229 | MI |
| 500 | 0,736192 | MI |
| 1.000 | 0,755723 | In |

Đường cong còn tăng đến 1.000 SNP. Để kiểm soát tài nguyên, khảo sát tiếp 21 cấu hình gồm phương án tốt nhất theo AIM và K, phương án 500 SNP có điểm cấp thấp nhất cao và phương án dùng ít SNP ứng viên. Sau đó điều chỉnh alpha của Categorical Naive Bayes, đối chiếu prior theo tần suất lớp và prior đều.

Đánh giá dùng các panel đã tạo riêng theo từng fold trên Train. Kết quả cuối sẽ ghi rõ đây là development CV.

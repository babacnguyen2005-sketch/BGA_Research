# Báo cáo tổng hợp nghiên cứu

## Phương pháp và phạm vi

Tối ưu kích thước trên 54 cách dựng pool, 11 phương pháp FS và 5 kích thước bằng Naive Bayes. KNN, DT và XGB đã đối chiếu ở mốc 500 SNP của lần chạy đã lưu. Chọn 21 cấu hình ANOVA_XGB_gain để khảo sát alpha và prior của CategoricalNB. Tất cả chọn cấu hình bằng development CV trên Train 2.561 mẫu và 7 cấp, theo nhóm gia đình. Phép thử độ ổn định dùng Jaccard giữa 10 cặp fold. Pareto xét F1 chung, F1 thấp nhất theo cấp, Jaccard, K và thời gian. Quy tắc xác định điểm cuối ưu tiên K nhỏ trong biên 0,005 F1, sau đó F1 cấp thấp nhất và Jaccard.

Cấu hình được chọn: GST, Top 0.5%, LD 500 kb / 0.5, Top_rieng, ANOVA_XGB_gain, K=1000, alpha=0.3, prior theo tần suất=True. Macro F1 development CV đạt 0.761621, thấp nhất theo cấp 0.633759, Jaccard 0.187143. Số cấu hình Pareto: 50.

## Phân loại phân cấp

Global 5 định tuyến đến một trong 5 mô hình local. Khi đánh giá CV, từng mô hình được fit trên Training fold. Các mô hình local dự đoán tất cả validation rồi chọn kết quả theo Global dự đoán. OracleLocal sử dụng nhãn superpopulation thật để định lượng lỗi định tuyến. Panel triển khai dùng SNP đồng thuận giữa các fold, ưu tiên tần suất xuất hiện rồi VariantID, sau đó huấn luyện trên toàn Train. CV mô tả quy trình với panel riêng từng fold, không phải đánh giá độc lập của panel đồng thuận.

| Model | Accuracy | Macro_F1 | Balanced_Accuracy |
| --- | --- | --- | --- |
| AFR | 0.764791 | 0.756425 | 0.750057 |
| AMR | 0.785589 | 0.770241 | 0.770873 |
| EAS | 0.785944 | 0.793705 | 0.801560 |
| EUR | 0.637105 | 0.649448 | 0.662237 |
| Flat | 0.642327 | 0.633759 | 0.633442 |
| Global | 0.990629 | 0.989188 | 0.988195 |
| Hierarchical | 0.735259 | 0.736306 | 0.737704 |
| OracleLocal | 0.740725 | 0.741716 | 0.743370 |
| SAS | 0.734008 | 0.738581 | 0.734949 |

## Giải thích SHAP

Mỗi điểm là giá trị Shapley interventional chính xác của log joint score theo lớp của CategoricalNB. Dùng phân bố genotype Train thực nghiệm làm nền. Đã kiểm tra tổng các phi cộng với giá trị nền tái tạo log joint score. Giá trị giải thích theo lớp và từng cá thể được lưu, đồng thời đối chiếu tương quan Spearman với AIM và FS. Kết quả thuộc mô hình cộng log score, không chuyển trực tiếp thành đóng góp vào xác suất posterior.

## Đánh giá cuối

Tập Test gồm 641 mẫu. Có ghi nhận các mẫu này từng được đánh giá trong lần chạy cũ theo hai cấp. Kết quả hiện tại do đó là đánh giá trên tập Test đã từng được sử dụng, và cần dữ liệu độc lập mới để kiểm chứng khách quan hơn. Các quyết định chọn panel và siêu tham số hiện tại dùng Train/CV. Genotype panel triển khai được đối chiếu với genotype Train trước khi đánh giá.

| Cap | Panel | SNP | Accuracy | Macro_F1 | Balanced_Accuracy |
| --- | --- | --- | --- | --- | --- |
| 5 | Panel_toi_uu | 1000 | 0.987520 | 0.986232 | 0.984597 |
| 26 | Panel_toi_uu | 1000 | 0.650546 | 0.632338 | 0.632702 |
| Hierarchical26 | Panel_toi_uu | 5966 | 0.750390 | 0.745714 | 0.747192 |
| 5 | Baseline_AIM_In_cung_K | 1000 | 0.976599 | 0.972535 | 0.970311 |
| 26 | Baseline_AIM_In_cung_K | 1000 | 0.564743 | 0.546586 | 0.543630 |
| Hierarchical26 | Baseline_AIM_In_cung_K | 5916 | 0.633385 | 0.612371 | 0.616231 |
| 5 | Gabara5 | 5 | 0.900156 | 0.876654 | 0.878990 |
| 26 | Gabara5 | 5 | 0.302652 | 0.176021 | 0.253796 |
| Hierarchical26 | Gabara5 | 5 | 0.299532 | 0.185649 | 0.251430 |
| 5 | Kidd55 | 55 | 0.965679 | 0.959712 | 0.957522 |
| 26 | Kidd55 | 55 | 0.450858 | 0.435526 | 0.435284 |
| Hierarchical26 | Kidd55 | 55 | 0.444618 | 0.429395 | 0.430036 |
| 5 | Seldin128 | 128 | 0.957878 | 0.950441 | 0.947493 |
| 26 | Seldin128 | 128 | 0.436817 | 0.427528 | 0.428615 |
| Hierarchical26 | Seldin128 | 128 | 0.425897 | 0.417738 | 0.418637 |
| 5 | Union170 | 170 | 0.968799 | 0.963087 | 0.960107 |
| 26 | Union170 | 170 | 0.508580 | 0.498793 | 0.497518 |
| Hierarchical26 | Union170 | 170 | 0.497660 | 0.486870 | 0.487808 |

Kết quả baseline AIM_In dùng cùng K, chọn đồng thuận theo fold và Naive Bayes với alpha=1. Panel tham chiếu dùng imputation mode học từ Train riêng từng cấp. Có bảng baseline CV đầy đủ của nghiên cứu trước để đối chiếu.

## Tài liệu tái lập

Các checkpoint lưu mã SHA-256 cho đầu ra. Mã nguồn dùng các tập dữ liệu do pipeline trước chuẩn bị. Kết quả có định danh cá thể, genotype, fitted models và cache chỉ lưu cục bộ. Thư mục GitHub chứa mã, panel và bảng tổng hợp.

## Kiểm chứng bổ sung

Các phân tích hậu kiểm trên Development CV giúp đánh giá độ nhạy của cấu hình đã khóa. Bootstrap theo nhóm gia đình sử dụng các dự đoán có sẵn. Chi tiết phương pháp, manifest SNP và các giới hạn được trình bày trong [báo cáo kiểm chứng bổ sung](kiem_chung_bo_sung.md).

### Khoảng tin cậy bootstrap 95%

| Tập dự đoán | Macro F1 / chênh lệch | Ước lượng | CI dưới | CI trên |
| --- | --- | --- | --- | --- |
| CV_OOF | Global | 0,989214 | 0,983299 | 0,994583 |
| CV_OOF | Flat | 0,636311 | 0,614134 | 0,655374 |
| CV_OOF | Hierarchical | 0,738214 | 0,715899 | 0,756562 |
| CV_OOF | Hierarchical_minus_Flat | 0,101903 | 0,076789 | 0,126070 |
| Test_reused | Global | 0,986232 | 0,971388 | 0,996922 |
| Test_reused | Flat | 0,632338 | 0,587087 | 0,661848 |
| Test_reused | Hierarchical | 0,745714 | 0,704777 | 0,773830 |
| Test_reused | Hierarchical_minus_Flat | 0,113376 | 0,068014 | 0,161492 |

2.000 lượt bootstrap theo nhóm gia đình (1.480 nhóm CV OOF, 369 nhóm Test đã tái sử dụng). Các CI mô tả bất định có điều kiện trên dự đoán đã lưu, chưa bao gồm bất định lựa chọn đặc trưng và cấu hình.

### So sánh cùng ngân sách SNP

| Thiết kế | Macro F1 CV trung bình fold |
| --- | --- |
| Flat 26, 1.000 SNP | 0,633759 |
| Hierarchical 26, dùng chung panel Flat 1.000 SNP | 0,632359 |
| Hierarchical 26, panel từng cấp | 0,736306 |

Cấu hình phân cấp gốc dùng 5.966 SNP khác nhau khi triển khai. Trong thử nghiệm dùng chung panel Flat 1.000 SNP, phân cấp có hiệu năng gần Flat. Cần tối ưu panel phân cấp dưới ngân sách chung để đánh giá đầy đủ lợi thế kiến trúc.

### Độ nhạy kích thước panel

| Thiết kế | K trung bình | SNP gain dương trung bình | Macro F1 CV 7 cấp |
| --- | --- | --- | --- |
| GainPositive | 664,3 | 664,3 | 0,761317 |
| K1000 | 1000,0 | 664,3 | 0,761621 |
| K1500 | 1500,0 | 735,7 | 0,771381 |
| K2000 | 2000,0 | 807,2 | 0,768534 |
| K3000 | 3000,0 | 818,5 | 0,780989 |

K=3.000 có F1 cao hơn K=1.000 trong hậu kiểm. Chọn K tối ưu cần được xác nhận trong quy trình đánh giá độc lập với vòng lựa chọn; hồ sơ hiện hành vẫn lưu cấu hình K=1.000 đã khóa.

### Tuning Naive Bayes trên cùng lưới

| Panel | Alpha | Fit prior | Macro F1 CV 7 cấp |
| --- | --- | --- | --- |
| Panel_toi_uu | 0.3 | 1 | 0,761621 |
| Baseline_AIM_In_cung_K | 0.1 | 0 | 0,686423 |
| Union170 | 0.3 | 1 | 0,564719 |
| Seldin128 | 0.3 | 0 | 0,501318 |
| Kidd55 | 0.3 | 0 | 0,499338 |
| Gabara5 | 3.0 | 0 | 0,335049 |

Lưới alpha 0,1/0,3/1/3/10 và hai chế độ prior áp dụng cho panel tối ưu, Baseline AIM_In cùng K và các panel tham chiếu. Các chỉ số Test lịch sử phía trên dùng thiết lập alpha gốc của baseline và tham chiếu.

### Giới hạn nghiên cứu còn lại

- Test 641 mẫu đã tái sử dụng; cần cohort độc lập và nested CV toàn pipeline để đánh giá khả năng khái quát hóa.
- KNN, DT và XGBoost chưa được tune trong cùng lưới tối ưu.
- Jaccard panel trung bình 0,1871; panel đồng thuận triển khai cần đánh giá độc lập.
- Manifest gồm 7.000 dòng cấp × SNP, 21 dòng có rsID từ đối chiếu tham chiếu cục bộ. Các dòng còn lại cần xác minh trên đúng genome build và allele.
- Nguồn đầu ra thô 9.3 lịch sử còn thiếu. Phần giao 147 tổ hợp cấu hình × cấp đã đối chiếu với lần chạy cuối; giới hạn này cần giữ khi diễn giải 9.4.

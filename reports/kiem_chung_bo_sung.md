# Kiểm chứng bổ sung sau rà soát

Phân tích trên 5 fold phát triển, mỗi tổ hợp dùng cùng thiết kế GST / Top 0,5% / LD 500 kb / r² 0,5 / Top riêng / ANOVA_XGB_gain. Dữ liệu Test đã được đánh giá trước đây. Bootstrap sử dụng dự đoán đã lưu, không chạy đánh giá Test mới.

## Ngân sách SNP và phân loại phân cấp

| Thiết kế | Macro F1 CV (trung bình fold) |
|---|---:|
| Flat 26, 1.000 SNP | 0,633759 |
| Hierarchical 26, chia sẻ cùng 1.000 SNP Flat | 0,632359 |
| Hierarchical 26, panel riêng mỗi cấp | 0,736306 |

Ở ngân sách 1.000 SNP, lợi thế phân cấp trong thiết kế chia sẻ panel không xuất hiện. Mức tăng gốc có thể liên quan đến cả kiến trúc lẫn panel riêng với 5.966 SNP trong cấu hình triển khai. Kết quả chỉ đại diện cho cách chia sẻ panel Flat; cần thiết kế panel tối ưu riêng dưới ngân sách chung để kết luận rộng hơn.

## Kích thước và SNP gain dương

| K | Macro F1 trung bình 7 cấp |
|---|---:|
| 1.000 | 0,761621 |
| 1.500 | 0,771381 |
| 2.000 | 0,768534 |
| 3.000 | 0,780989 |
| Chỉ gain dương, trung bình 664 SNP | 0,761317 |

Tất cả 35 tổ hợp có đủ ứng viên đến 3.000 SNP. K=1.000 nằm ở biên của lưới cũ và chưa thể gọi là tối ưu toàn cục. Sau giới hạn riêng theo cấu hình AIM/LD đã chọn, 30/35 panel K=1.000 có phần tử gain bằng 0 (trung bình 664 SNP gain dương). Đây là không gian sau giới hạn AIM/LD, khác phép thống kê 9.2f trên pool FS rộng. Mức F1 gần nhau khi dùng gain dương gợi ý khả năng giảm số SNP. Các thí nghiệm bổ sung là hậu kiểm, cần xác nhận bằng quy trình chọn panel độc lập. Cấu hình khóa lịch sử vẫn là K=1.000.

## Tuning tham chiếu

Dùng cùng năm alpha (0,1; 0,3; 1; 3; 10) và hai chế độ prior cho NB trên Development CV. Macro F1 tốt nhất của panel tối ưu 0,761621; Baseline AIM_In cùng K 0,686423; Union170 0,564719; Seldin128 0,501318; Kidd55 0,499338; Gabara5 0,335049. Các panel tham chiếu có ngân sách khác nhau theo định nghĩa gốc. Thử nghiệm này chưa tune KNN, DT, XGB và chưa kiểm chứng lựa chọn alpha bằng nested CV.

## Khoảng tin cậy

Bootstrap percentile 95% với 2.000 lần lấy mẫu lại theo nhóm gia đình. Ở OOF, Flat 26 đạt 0,636311 (0,614134–0,655374), hierarchical đạt 0,738214 (0,715899–0,756562); chênh lệch ghép cặp 0,101903 (0,076789–0,126070). Trên dự đoán Test cũ, chênh lệch 0,113376 (0,068014–0,161492). Các khoảng này có điều kiện trên dự đoán đã lưu, không đo bất định của cả quá trình lựa chọn/học mô hình, cũng không khôi phục tính độc lập của Test. Macro F1 OOF tính gộp cá thể khác trung bình Macro F1 từng fold.

## SHAP, AIM và FS

Tương quan Spearman SHAP với FS ở Global 5 khoảng −0,183 và Flat 26 khoảng 0,033. AIM đo chênh lệch tần số allele giữa quần thể; gain XGB đo đóng góp vào tách nhánh cây; SHAP dùng log joint score của Naive Bayes với background Train và tổng hợp trị tuyệt đối theo lớp. Các đại lượng có mục tiêu, mô hình và phân bố khác nhau. Tương quan nhỏ hoặc âm cho thấy thứ hạng phụ thuộc vào cách đo; không đủ cơ sở để kết luận một điểm số sai. Jaccard panel 0,1871 cho thấy tính ổn định giữa fold còn thấp.

## Manifest panel

Manifest gồm 7.000 dòng (7 cấp × 1.000 SNP), VariantID, CHROM/POS/REF/ALT, GRCh38, số fold, điểm GST và gain trung bình trên các fold có điểm, số fold gain dương. Có 21 dòng khớp rsID từ manifest tham chiếu cục bộ. Các dòng khác để trống rsID chờ đối chiếu dbSNP theo đúng build và allele.

## Việc cần xác nhận tiếp

Nested CV đầy đủ cần lặp QC, AIM, LD, FS và chọn cấu hình trong vòng trong của từng outer fold. Kiểm chứng trên bộ mẫu độc lập đặc biệt cần thiết vì 641 mẫu Test đã tái sử dụng. Cần đánh giá panel đồng thuận độc lập, tối ưu ngân sách phân cấp và xác minh rsID trước thiết kế assay. Các bảng CSV nằm tại data/processed/nghien_cuu_cuoi/bo_sung (bản đầy đủ) hoặc results/bo_sung (hồ sơ Git).


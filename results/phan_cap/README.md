# Panel AIM-SNP tối ưu

7 panel dùng cấu hình P05 (GST, Top 0,5%, LD 500 kb với r² = 0,5, Top riêng, ANOVA_XGB_gain, K = 1.000). Panel đồng thuận được chọn từ 5 fold trên Train. Tổng cộng 7.000 lượt SNP và 6.722 vị trí SNP khác nhau.

| Panel | Bài toán | SNP |
|---|---|---:|
| [panel_5.csv](panel_5.csv) | 5 siêu quần thể | 1.000 |
| [panel_26.csv](panel_26.csv) | Phân loại trực tiếp 26 quần thể | 1.000 |
| [panel_AFR.csv](panel_AFR.csv) | Quần thể thuộc AFR | 1.000 |
| [panel_AMR.csv](panel_AMR.csv) | Quần thể thuộc AMR | 1.000 |
| [panel_EAS.csv](panel_EAS.csv) | Quần thể thuộc EAS | 1.000 |
| [panel_EUR.csv](panel_EUR.csv) | Quần thể thuộc EUR | 1.000 |
| [panel_SAS.csv](panel_SAS.csv) | Quần thể thuộc SAS | 1.000 |

## Các trường dữ liệu

9 cột đầu là `CHROM, POS, ID, REF, ALT, QUAL, FILTER, INFO, FORMAT` của từng record được truy xuất bằng bcftools từ 22 VCF autosomal 1000 Genomes high-coverage GRCh38. `POS` là tọa độ 1-based. `ID` là mã trong VCF (dạng NST:POS:REF:ALT), `.` biểu thị trường VCF không có giá trị. `INFO` giữ nguyên thống kê toàn bộ cohort trong VCF nguồn để tra cứu record. Cột FORMAT mô tả định dạng kiểu gen. Các cột kiểu gen của từng cá thể không được xuất trong danh sách panel.

`VariantID` giữ mã SNP của pipeline. `FoldCount` là số fold chọn SNP đó (1–5). Các dòng được sắp theo số NST và tọa độ tăng dần. Thứ tự đầu vào của model gốc được giữ trong tệp khóa tại máy nghiên cứu. Danh sách này dùng để đối chiếu SNP theo mã và allele.

Chi tiết điểm AIM, gain và thông tin rsID đã xác minh xem [manifest panel](../bo_sung/manifest_panel.csv). Panel baseline AIM In dùng làm mốc so sánh trong nghiên cứu và được lưu ở bản bga-analysis đầy đủ. [Kết quả Test](../danh_gia/metrics_test.csv) vẫn có chỉ số đối chiếu baseline.

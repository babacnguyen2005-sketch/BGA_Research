# Kiểm soát chất lượng SNP

Phần 6 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

QC cấu trúc nhằm giữ các record có thể mã hóa nhất quán; sau đó kiểm tra missingness và MAC trên dữ liệu training của từng fold. Dùng MAC ≥ 5, không áp dụng một ngưỡng MAF cố định chung. QC theo fold phục vụ tính AIM, lựa chọn đặc trưng và ML mà không dùng genotype validation/Test để quyết định SNP.

| Giai đoạn | Fold | SNP trước | SNP sau | SNP loại | Tỷ lệ giữ (%) |
| --- | --- | --- | --- | --- | --- |
| Dau vao QC | All | 61.599.150 | 61.599.150 | 0 | 100,00 |
| QC cau truc | All | 61.599.150 | 60.349.444 | 1.249.706 | 97,97 |
| MAC >= 5 | 1 | 60.349.444 | 27.746.115 | 32.603.329 | 45,98 |
| MAC >= 5 | 2 | 60.349.444 | 27.731.910 | 32.617.534 | 45,95 |
| MAC >= 5 | 3 | 60.349.444 | 27.732.538 | 32.616.906 | 45,95 |
| MAC >= 5 | 4 | 60.349.444 | 27.762.268 | 32.587.176 | 46,00 |
| MAC >= 5 | 5 | 60.349.444 | 27.742.306 | 32.607.138 | 45,97 |

| Số fold đạt QC | Số SNP |
| --- | --- |
| 0 | 30.321.643 |
| 1 | 438.380 |
| 2 | 1.290.477 |
| 3 | 1.794.122 |
| 4 | 2.210.673 |
| 5 | 24.294.149 |

## Kết luận

Số SNP sau QC cấu trúc là 60.349.444. MAC ≥ 5 giữ khoảng 27,74 triệu SNP mỗi fold, trong đó 24.294.149 SNP đạt QC cả 5 fold. Độ phủ giữa fold dùng để mô tả tính ổn định QC. Các tập SNP từng fold được giữ riêng cho thực nghiệm.

## Bảng và mã đối chiếu

- [Quá trình lọc](../../results/06_Quality_Control/tong_hop_qua_trinh_loc_snp.csv)
- [Ổn định QC](../../results/06_Quality_Control/do_on_dinh_genome.csv)
- [Mã QC](../../scripts/10_qc_genome)

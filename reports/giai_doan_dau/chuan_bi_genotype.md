# Chuẩn bị genotype Train

Phần 5 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Trích xuất các genotype theo SampleID của Train bằng bcftools và chuẩn bị dữ liệu genome dạng PLINK2 PGEN/PVAR/PSAM. Với panel tham chiếu, mã hóa số bản sao allele mục tiêu thành 0/1/2, giữ giá trị thiếu theo quy tắc manifest. Kiểm tra số mẫu, biến thể và genotype sau trích xuất.

| Panel | Cá thể | SNP | Ô genotype thiếu | Tỷ lệ thiếu (%) |
| --- | --- | --- | --- | --- |
| Gabara5 | 2.561 | 5 | 0 | 0,000000 |
| Kidd55 | 2.561 | 55 | 0 | 0,000000 |
| Seldin128 | 2.561 | 128 | 10 | 0,003051 |

Genome Train có 22 NST, 2.561 mẫu, 61.599.150 record SNP/biến thể đầu vào, 0 ID lặp và 621.180 vị trí có nhiều record. Dung lượng genotype genome đã chuẩn bị là 7,27 GiB.

## Kết luận

Trích xuất đã tạo dữ liệu Train cho QC genome và đánh giá trên panel tham chiếu. Các vị trí nhiều record được đưa vào bước QC cấu trúc. Giá trị thiếu được giữ khi chuẩn bị genotype; imputation cho ML thực hiện trong từng fold với thống kê Train.

## Bảng và mã đối chiếu

- [Dosage tổng hợp](../../results/05_Genotype/tong_hop_dosage_panel.csv)
- [Genome Train](../../results/05_Genotype/tong_hop_genome_train.csv)
- [Mã genome](../../scripts/09_chuan_bi_genome)

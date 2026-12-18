# Chuẩn hóa panel SNP tham chiếu

Phần 3 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Chuẩn bị Gabara5, Kidd55 và Seldin128 để làm mốc đối chiếu. Định vị các rsID theo GRCh38, kiểm tra CHROM/POS/REF/ALT với VCF, quy định allele mã hóa và xử lý trường hợp allele ngoài panel hoặc genotype thiếu. Tạo manifest hợp nhất giữ thông tin thuộc từng panel.

| Panel | Số SNP | Genome build |
| --- | --- | --- |
| Gabara5 | 5 | GRCh38 |
| Kidd55 | 55 | GRCh38 |
| Seldin128 | 128 | GRCh38 |
| Ket_hop | 170 | GRCh38 |

Gabara5 nằm trong Kidd55; Kidd55 giao Seldin128 ở 13 SNP và Gabara5 không giao Seldin128. Hợp ba panel gồm 170 SNP.

## Kết luận

Manifest chính thức ghi allele, tọa độ, mã biến thể VCF và quy tắc mã hóa. Cùng cách mã hóa này được dùng để trích xuất dosage tham chiếu trong các so sánh ML. Các panel có kích thước khác nhau.

## Bảng và mã đối chiếu

- [Manifest 170 SNP](../../results/03_Panel_tham_chieu/manifest_ket_hop170_chinh_thuc.csv)
- [Giao panel](../../results/03_Panel_tham_chieu/giao_giua_cac_panel.csv)
- [Hợp nhất](../../scripts/07_ket_hop_panel)

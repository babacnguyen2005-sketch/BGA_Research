# Kiểm chứng dữ liệu đầu vào

Phần 1 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Kiểm tra tệp VCF autosomal nén, chỉ mục và sự nhất quán của mẫu trước khi xử lý genotype. Nguồn là bộ 1000 Genomes Project high coverage, hệ tọa độ GRCh38. Kiểm tra kích thước, CRC gzip, số mẫu, thứ tự mẫu, contig và truy vấn vị trí bằng chỉ mục.

| Chỉ tiêu | Kết quả |
| --- | --- |
| Nhiễm sắc thể | 22 |
| Cá thể | 3.202 |
| Population | 26 |
| Superpopulation | 5 |
| Dung lượng VCF | 27,72 GiB |
| Kiểm tra tệp đạt | 22/22 |
| Header đạt | 22/22 |
| Truy vấn index đạt | 22/22 |

## Kết luận

Bộ VCF đủ 22 nhiễm sắc thể, thứ tự và tập 3.202 mẫu nhất quán theo manifest. Header có 22/22 tệp thiếu trường reference; hồ sơ sử dụng định danh nguồn và contig GRCh38, nên giữ thông tin này khi kiểm tra tọa độ. Dữ liệu đầu vào đã được kiểm tra toàn vẹn ở mức ghi nhận trong các manifest.

## Bảng và mã đối chiếu

- [Bảng tổng hợp](../../results/01_Kiem_chung_du_lieu/tong_hop_du_lieu_dau_vao.csv)
- [Header](../../results/01_Kiem_chung_du_lieu/header_manifest.csv)
- [Truy vấn chỉ mục](../../results/01_Kiem_chung_du_lieu/index_query_manifest.csv)
- [Mã kiểm chứng](../../scripts/01_kiem_chung_du_lieu)

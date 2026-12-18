# Metadata và phân nhóm gia đình

Phần 2 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Chuẩn hóa metadata và pedigree theo SampleID; xác định nhóm liên thông gia đình. Tính KING từ SNP đã QC và LD pruning, đối chiếu quan hệ theo pedigree, sau đó ghép các nhóm có liên hệ gần bậc 1–2 (kinship ≥ 0,0884) để xây dựng nhóm dùng trong bước chia mẫu.

| Phương pháp | Cá thể | Nhóm | Nhóm nhiều thành viên | Cỡ nhóm lớn nhất |
| --- | --- | --- | --- | --- |
| Pedigree | 3.202 | 1.869 | 680 | 6 |
| Pedigree_KING | 3.202 | 1.849 | 677 | 12 |

SNP dùng tính KING giảm từ 61.599.150 xuống 7.021.579 sau QC và 279.763 sau LD pruning.

| Quan hệ | Số cặp |
| --- | --- |
| Mau_trung_sinh_doi | 0 |
| Ho_hang_bac_1 | 1.232 |
| Ho_hang_bac_2 | 38 |
| Ho_hang_bac_3 | 61 |
| Quan_he_xa_hon | 5.123.470 |

## Kết luận

Nhóm Pedigree_KING có 1.849 nhóm trên 3.202 mẫu. Mối quan hệ gần đã phát hiện được dùng làm ràng buộc khi chia Train/Test và fold, nhằm giảm phụ thuộc giữa các tập. Kết quả KING là ước lượng quan hệ từ dữ liệu genotype và ngưỡng đã chọn.

## Bảng và mã đối chiếu

- [So sánh nhóm](../../results/02_Phan_nhom_gia_dinh/so_sanh_pedigree_king.csv)
- [Thống kê KING](../../results/02_Phan_nhom_gia_dinh/thong_ke_quan_he_king.csv)
- [Mã pedigree](../../scripts/02_metadata_pedigree)
- [Mã KING](../../scripts/03_king)

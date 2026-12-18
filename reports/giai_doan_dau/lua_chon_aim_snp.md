# Tính điểm và lựa chọn AIM-SNP

Phần 7 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Tính GST, In, MI trên Train của từng fold và cấp. So sánh tỷ lệ Top 0,1%, 0,5%, 1%; LD 100 kb/r²=0,8, 500 kb/r²=0,5 và 500 kb/r²=0,2; chiến lược Union và Top riêng. Các mảng điểm và thứ hạng giữ theo từng fold. Jaccard dùng so sánh độ trùng ứng viên giữa fold.

| Chỉ tiêu | Số lượng |
| --- | --- |
| Tổ hợp NST × fold | 110 |
| Lượt SNP tính điểm | 138.715.137 |
| Tổ hợp fold × cấp | 35 |
| Tổ hợp LD | 945 |
| Panel theo fold | 1.890 |
| Cấu hình tổng hợp | 378 |
| So sánh Jaccard | 3.780 |

## Kết luận

Có 1.890 panel ứng viên (54 thiết kế × 35 fold/cấp). Điểm AIM có thang đo khác nhau; lựa chọn phương pháp dựa vào kết quả ML và các tiêu chí tiếp theo. Các số lượt SNP và giá trị điểm tích lũy qua fold khác số SNP duy nhất. Thực nghiệm sử dụng Train/CV.

## Bảng và mã đối chiếu

- [Quy mô AIM](../../results/07_AIM_Selection/tong_hop_quy_mo_aim.csv)
- [Cấu hình panel](../../data/processed/aim_selection/ld_genome/tong_hop/cau_hinh_panel_theo_fold.csv)
- [Jaccard](../../data/processed/aim_selection/ld_genome/tong_hop/jaccard_giua_fold.csv)
- [Mã AIM](../../scripts/11_aim_selection)

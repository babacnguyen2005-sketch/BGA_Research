# Chuẩn bị và đánh giá panel AIM

Tạo panel theo GST, In, MI, ba tỷ lệ Top, ba cấu hình LD, hai chiến lược, 54 thiết kế trên 35 fold × cấp. Kế hoạch hiện hành gồm 122.850 cấu hình panel/FS/K, tương ứng 491.400 tổ hợp khi nhân bốn mô hình. Checkpoint hiện hành lưu kế hoạch và NB pilot. Đầu ra thô của toàn bộ lần chạy 9.3 cũ không còn đầy đủ. Lần chạy đã được tổng hợp ở 9.4 thành 3.132 dòng cấu hình và 54 thiết kế mốc. Bảng dưới đây trích từ bản tổng hợp lịch sử, NB ở K=1.000.

| AIM | Top_pct | Cua_so_kb | Nguong_r2 | Chien_luoc | FS | K | Macro_F1_overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| In | 1.000000 | 500 | 0.500000 | Union | ANOVA_XGB_gain | 1000 | 0.755723 |
| In | 0.500000 | 500 | 0.500000 | Union | ANOVA_XGB_gain | 1000 | 0.755567 |
| GST | 0.500000 | 500 | 0.500000 | Top_rieng | ANOVA_XGB_gain | 1000 | 0.754325 |
| GST | 1.000000 | 500 | 0.500000 | Top_rieng | ANOVA_XGB_gain | 1000 | 0.753705 |
| In | 0.500000 | 500 | 0.500000 | Top_rieng | ANOVA_XGB_gain | 1000 | 0.753581 |
| In | 1.000000 | 500 | 0.500000 | Top_rieng | ANOVA_XGB_gain | 1000 | 0.753506 |
| GST | 1.000000 | 500 | 0.500000 | Union | ANOVA_XGB_gain | 1000 | 0.753200 |
| GST | 0.500000 | 500 | 0.500000 | Union | ANOVA_XGB_gain | 1000 | 0.753068 |

Dữ liệu nguồn hiện hành của bước 9.3 khác phiên bản nguồn dùng lúc khóa 9.4. Hồ sơ đối chiếu đi kèm ghi rõ tệp còn tồn tại, hash và kết quả tái kiểm tra. Kết quả ML cuối cùng được tính lại trên fold phát triển.

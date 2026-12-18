# So sánh phương pháp chọn đặc trưng

| Bước | Nội dung | Bằng chứng |
|---|---|---|
| 9.2a | Kiểm tra độ bao phủ genotype của 1.890 cấu hình | bao_phu_genotype |
| 9.2b | Trích xuất genotype bổ sung theo fold | genotype_bo_sung |
| 9.2c | Tính điểm và thứ hạng FS từ Train | diem_feature_selection |
| 9.2d | Đánh giá ML theo fold/cấp/kích thước | danh_gia_feature_selection |
| 9.2e | Tổng hợp F1, ổn định, Pareto, ngẫu nhiên | phan_tich_feature_selection |
| 9.2f | Kiểm tra importance bằng 0 | kiem_tra_feature_importance |

Mỗi fold/cấp được tính FS trên Train của fold. Xếp hạng dưới đây lấy từ bảng tổng hợp 7 cấp hiện hành.

| Model | K | Phuong_phap | Macro_F1_overall | Macro_F1_min_cap |
| --- | --- | --- | --- | --- |
| DT | 50 | ANOVA_XGB_gain | 0.478461 | 0.246885 |
| DT | 100 | ANOVA_XGB_gain | 0.473960 | 0.282657 |
| DT | 200 | ANOVA_XGB_gain | 0.473092 | 0.276887 |
| DT | 500 | Chi2 | 0.469101 | 0.278471 |
| DT | 1000 | AIM_NormMean | 0.479500 | 0.286427 |
| KNN | 50 | ANOVA_XGB_gain | 0.476355 | 0.238183 |
| KNN | 100 | ANOVA_XGB_gain | 0.479199 | 0.265855 |
| KNN | 200 | MAC | 0.498409 | 0.246634 |
| KNN | 500 | MAC | 0.558251 | 0.263546 |
| KNN | 1000 | MAC | 0.598737 | 0.311755 |
| NB | 50 | ANOVA_XGB_gain | 0.587264 | 0.327748 |
| NB | 100 | ANOVA_XGB_gain | 0.634864 | 0.396498 |
| NB | 200 | ANOVA_XGB_gain | 0.686943 | 0.476241 |
| NB | 500 | ANOVA_XGB_gain | 0.731185 | 0.536127 |
| NB | 1000 | ANOVA_XGB_gain | 0.748757 | 0.591154 |
| XGB | 50 | ANOVA_XGB_gain | 0.553542 | 0.300721 |
| XGB | 100 | ANOVA_XGB_gain | 0.575036 | 0.377332 |
| XGB | 200 | ANOVA_XGB_gain | 0.602825 | 0.407689 |
| XGB | 500 | ANOVA_XGB_gain | 0.634618 | 0.433529 |
| XGB | 1000 | ANOVA_XGB_gain | 0.654029 | 0.473267 |

Kiểm tra importance: 163/350 panel có SNP điểm 0 (DT và XGB gain, nhiều K). Xem thêm phân tích độ nhạy khi giữ SNP gain dương. Bước cuối chọn ANOVA_XGB_gain trong cấu hình GST, trên Development CV. Các bảng chi tiết nằm tại data/processed/phase9/01_feature_selection.

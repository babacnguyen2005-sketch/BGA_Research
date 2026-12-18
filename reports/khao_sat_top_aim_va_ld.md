# Phần 9.4 · Khảo sát Top AIM và LD

**Đã hoàn thành ngày 17/12/2026.** Kết quả dưới đây dùng 5 fold và 7 cấp phân loại. Macro F1 chung là trung bình đều của 7 cấp. Mốc chính là Naive Bayes, `ANOVA_XGB_gain` và 500 SNP.

## 1. Thiết kế và kiểm chứng

- So sánh 3 mức Top AIM (0,1%, 0,5%, 1%), 3 cấu hình LD (100 kb với r² = 0,8, 500 kb với r² = 0,5, 500 kb với r² = 0,2) và 2 chiến lược (Union, Top riêng). Giữ đủ GST, In và MI, tổng cộng 54 thiết kế và 1.890 tập ứng viên trên 35 tổ hợp fold × cấp.
- Mỗi phép so sánh ghép cùng fold, cấp, AIM, phương pháp chọn đặc trưng, số SNP, mô hình và các yếu tố còn lại. Với hai cấu hình LD cùng cửa sổ 500 kb, chênh lệch phản ánh thay đổi ngưỡng r² trong thiết kế này. So sánh 100 kb với 500 kb đồng thời thay đổi cửa sổ và ngưỡng.
- Dùng kết quả Development CV của 9.3. Kiểm tra SHA-256 các đầu ra và tệp nguồn của lần chạy 9.3, dựng lại 3.132 dòng tổng hợp từ 128.520 dòng gốc, rồi đối chiếu các chỉ số với 9.3 ở sai số tuyệt đối tối đa 10⁻¹². Kiểm tra thêm 3.780 cặp fold từ bảng Jaccard Phần 7 bằng số lượng giao, hợp và số SNP của hai fold. Bốn phép so sánh chính được tính lại bằng một đoạn kiểm chứng độc lập.
- Phần 9.4 có 0 lượt huấn luyện mới và dùng các đầu ra Train/CV. Bản chạy cũ theo thiết kế hai cấp từng đánh giá trên 641 mẫu Test. Script tạo panel của 9.3 đã được sửa sau lần chạy và hiện khác SHA-256. Phần 9.4 dùng trực tiếp các đầu ra 9.3 đã đối chiếu.

## 2. Kết quả ghép cặp tại mốc 500 SNP

| Thay đổi | Chênh Macro F1 | Số cấp tăng / 7 |
|---|---:|---:|
| Top 0,1% → 0,5% | +0,003493 | 4 |
| Top 0,5% → 1% | +0,000153 | 5 |
| LD 100 kb / 0,8 → 500 kb / 0,5 | +0,001436 | 5 |
| LD 500 kb / 0,5 → 500 kb / 0,2 | −0,001647 | 3 |
| Top riêng → Union | +0,001298 | 5 |

### Top AIM

Tăng Top từ 0,1% lên 0,5% giúp Macro F1 chung tăng ở cả 5 fold tại mốc chính. Tăng tiếp lên 1% chỉ thêm khoảng 0,00015 Macro F1 trong khi số SNP còn lại sau LD tăng từ khoảng 29.729 lên 59.423 trên trung bình các cấu hình. Riêng MI + Top riêng + 500 kb / 0,5, Top 0,5% đạt 0,735937 và dùng trung bình 22.196 SNP ứng viên. Top 1% đạt 0,736192 với trung bình 44.854 SNP ứng viên.

### Ngưỡng LD

Ở cửa sổ 500 kb, giảm ngưỡng từ 0,5 xuống 0,2 giảm số SNP ứng viên trung bình từ 29.882 xuống 17.505, tương đương khoảng 41%. Macro F1 chung giảm 0,00165, trong khi cấp 26 tăng 0,02298 và EUR tăng 0,01602. AFR giảm 0,02301, AMR giảm 0,01260 và SAS giảm 0,01246.

Jaccard sau LD trung bình giảm từ 0,369 xuống 0,321. Đây là độ trùng **tập SNP ứng viên** giữa các fold. Độ ổn định của panel cuối là đối tượng của bước 9.7.

## 3. Kiểm tra theo mô hình, phương pháp chọn đặc trưng và kích thước

Hiệu ứng đổi theo phương pháp chọn đặc trưng và kích thước. Với Naive Bayes và `ANOVA_XGB_gain` tại 1.000 SNP, LD 500 kb / 0,2 thấp hơn 500 kb / 0,5 khoảng 0,00678 Macro F1. Lấy trung bình đều trên cả 11 phương pháp chọn đặc trưng và 5 kích thước của Naive Bayes, chiều chênh lệch đảo lại, thành +0,00703. Tương tự, Top 0,5% hơn Top 0,1% ở mốc chính nhưng kém 0,00492 trên trung bình rộng. Mốc 500 SNP của KNN, Decision Tree và XGBoost cũng chọn các thiết kế dẫn đầu khác nhau.

Các cặp cấu hình dùng chung các fold đã lưu. Các so sánh mô tả kết quả trên Development CV. Báo cáo giữ chênh lệch theo cấp, theo fold và theo AIM để thấy độ nhạy của kết luận.

## 4. Ứng viên chuyển sang 9.5

Trong phạm vi không thấp hơn cấu hình tốt nhất cùng AIM quá 0,005 Macro F1 ở mốc chính, các phương án có ít SNP ứng viên nhất là:

| AIM | Top | LD | Chiến lược | SNP ứng viên TB | Macro F1 |
|---|---:|---|---|---:|---:|
| GST | 0,1% | 500 kb / 0,2 | Top riêng | 3.206 | 0,730859 |
| In | 0,1% | 500 kb / 0,5 | Top riêng | 4.399 | 0,730721 |
| MI | 0,1% | 500 kb / 0,2 | Union | 4.456 | 0,731646 |

Ba dòng này là các phương án gọn để đối chiếu khi khảo sát kích thước panel. Giữ cả GST, In và MI trong lưới kết quả. Với MI, Top 0,5% và Top 1% ở 500 kb / 0,5 đáng đưa vào so sánh vì chênh lệch nhỏ ở 500 SNP và chi phí tập ứng viên khác nhau.

## 5. Mã nguồn và các bảng để rà soát

- `load_inputs()` và `validate_pool()` kiểm tra nguồn, lưới cấu hình và số đếm Jaccard.
- `combine_random()` gộp ba seed của Random trước khi tổng hợp. `aggregate_score()` tổng hợp theo cấp và đối chiếu với 9.3.
- `paired_effect()` ghép cấu hình theo khóa. `effect_tables()` ghi cả kết quả chung, theo AIM và theo cấp.
- `assemble()` nối điểm với số SNP, Jaccard và tỷ lệ gain dương, rồi lập bảng các phương án trong biên 0,005, 0,01 và 0,02.

Chạy từ thư mục gốc `bga-analysis` với Python đã dùng cho 9.3:

```powershell
python -B scripts/13_toi_uu_panel/phan_tich_top_aim_va_ld.py
```

Kết quả nằm trong `data/processed/phase9/03_top_aim_ld/`. Bắt đầu với `moc_nb_500.csv` để xem 54 thiết kế mốc và `chenh_lech_ghep_cap.csv` để xem các so sánh. Hai bảng `luoi_top_ld_7_cap.csv` và `macro_f1_theo_cap.csv` chứa kết quả chi tiết.

## Đối chiếu khi bảo trì hồ sơ

Kết quả và checkpoint gốc 9.4 được giữ nguyên. Một số nguồn thô của 9.3 đã được thay bởi kế hoạch/pilot hiện hành. Trạng thái nguồn chi tiết trong doi_chieu_nguon.json. Tái đối chiếu 147 tổ hợp cấu hình × cấp với lần chạy NB alpha=1, prior=True của tối ưu cuối, sai số Macro F1 lớn nhất 6.106226635438361e-16. Đây là kiểm tra phần giao có thể xác minh.

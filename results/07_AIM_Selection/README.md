# 07. AIM Selection

## Phạm vi

Tổng hợp kết quả lựa chọn AIM-SNP trên 22 nhiễm sắc thể,
5 fold và 7 cấp phân loại.

Ba phương pháp tính điểm: GST, In và MI.

Các ngưỡng Top: 0,1%, 0,5% và 1%.

Các cấu hình LD:

- 100 kb, r² = 0,8.
- 500 kb, r² = 0,5.
- 500 kb, r² = 0,2.

Hai chiến lược: Union và Top_rieng.

## Danh sách bảng

| File | Nội dung | Số dòng |
|---|---|---:|
| tong_hop_diem_theo_fold.csv | Điểm AIM theo fold | 105 |
| tong_hop_diem_theo_nst.csv | Điểm AIM theo NST và fold | 2310 |
| mac_theo_fold.csv | Kiểm tra MAC của SNP ứng viên | 35 |
| ld_theo_fold.csv | Kết quả LD theo fold | 945 |
| cau_hinh_panel_theo_fold.csv | Cấu hình panel theo fold | 1890 |
| jaccard_giua_fold.csv | Độ ổn định giữa các fold | 3780 |
| tong_hop_cau_hinh_ld.csv | Tổng hợp cấu hình LD | 378 |
| tong_hop_trung_panel.csv | Kiểm tra trùng panel | 35 |
| tong_hop_quy_mo_aim.csv | Quy mô thực nghiệm | 23 |
| tong_hop_diem_5_fold.csv | Tổng hợp điểm qua 5 fold | 21 |

## Lưu ý

- Tính điểm AIM và lựa chọn SNP sử dụng dữ liệu training
  tương ứng của từng fold.
- Không sử dụng tập Test.
- Tổng lượt SNP không phải số SNP duy nhất trên genome.
- Điểm trung bình và độ lệch chuẩn qua 5 fold là thống kê
  mô tả, không phải khoảng tin cậy.
- GST, In và MI có thang đo khác nhau.
  Không lựa chọn phương pháp chỉ dựa vào độ lớn của điểm.
- Không sử dụng giao hoặc hợp SNP giữa các fold
  làm panel chung để đánh giá cross-validation.
- Các cấu hình panel được lưu để minh chứng quá trình khảo sát,
  chưa phải panel tối ưu cuối cùng.
- Không đưa các mảng điểm AIM, genotype và danh sách SNP
  dung lượng lớn lên GitHub.
- Script tổng hợp được chạy từ dự án gốc có đầy đủ dữ liệu.
  Bản GitHub chỉ chứa mã nguồn và kết quả chọn lọc.
- Tám bảng nguồn được sao chép nguyên trạng.
  Hai bảng còn lại được tổng hợp từ kết quả đã có.

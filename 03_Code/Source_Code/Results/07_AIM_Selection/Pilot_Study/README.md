# Pilot Study - AIM Selection

## Phạm vi

Các khảo sát được thực hiện trên nhiễm sắc thể 22,
fold 1 của tập training.

Đây là kết quả khảo sát phương pháp, không phải
kết quả đánh giá toàn bộ genome hoặc tập Test.

## Quy mô

- 2.049 cá thể training.
- 1.186 cá thể đại diện gia đình.
- 419.156 SNP trong khảo sát điểm AIM.
- 26 population và 5 superpopulation.
- 16 bảng CSV với tổng cộng 306 dòng dữ liệu.

## 01_So_sanh_diem_AIM

So sánh GST, In và MI ở cấp 5 superpopulation
và cấp 26 population.

Nội dung gồm phân vị điểm, tương quan Spearman,
Jaccard, ngưỡng Top và các chiến lược kết hợp SNP.

Các tỷ lệ Top khảo sát gồm 0,1%, 0,5%, 1%,
2%, 5% và 10%.

Giữ toàn bộ SNP đồng điểm tại ranh giới Top.

## 02_AIM_theo_gia_dinh

So sánh điểm AIM giữa toàn bộ cá thể training
và tập cá thể đại diện gia đình.

Đánh giá sự thay đổi điểm, MAE, tương quan
Spearman, độ ổn định thứ hạng và tập Top SNP.

Không lọc lại MAC khi tính điểm trên tập đại diện.

Khảo sát cung cấp bằng chứng về độ nhạy của
điểm AIM đối với cấu trúc gia đình.

## 03_Khao_sat_LD

Khảo sát cửa sổ LD, ngưỡng r², chiến lược Union
và Top riêng, LD gộp và LD theo superpopulation.

Đối chiếu Greedy trực tiếp với phương pháp
tính các cặp LD đầy đủ.

Variant ID trong bảng khảo sát ba SNP là
định danh biến thể, không phải định danh cá thể.

NaN trong bảng r² được giữ nguyên từ dữ liệu nguồn,
không được thay thế bằng 0.

## 04_LD_local

Khảo sát phân bố MAC và Greedy LD pruning
trong từng superpopulation.

## Kiểm chứng

- Kiểm tra số dòng của 16 bảng.
- Đối chiếu SHA256 của 8 bảng với checkpoint.
- Kiểm tra SHA256 của toàn bộ 16 bảng sau sao chép.
- Tính lại các thống kê có thể kiểm tra từ bảng tổng hợp.

Không tính lại điểm AIM hoặc LD từ genotype.

## Giới hạn

- Không sử dụng tập Test.
- Không công bố genotype hoặc danh sách SampleID.
- Không công bố toàn bộ điểm AIM theo SNP.
- Không suy rộng kết quả pilot thành kết quả toàn genome.
- Không sử dụng pilot như một đánh giá độc lập.
- Chưa lựa chọn cấu hình AIM, LD, model hoặc
  kích thước panel tối ưu cuối cùng.

Các kết quả toàn genome và 5 fold được lưu riêng
trong thư mục 07_AIM_Selection.

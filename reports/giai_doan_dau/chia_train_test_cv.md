# Thiết kế Train, Test và cross-validation

Phần 4 — tổng hợp từ bảng kết quả hiện có.

## Mục tiêu và phương pháp

Chia khoảng 80/20 theo nhóm gia đình Pedigree_KING, cân bằng phân bố population trong phạm vi có thể. Trên Train, tạo 5 fold theo nhóm để giữ các thành viên gia đình cùng phía của mỗi phép chia. Kiểm chứng ID và các cặp KING gần qua Train/Test.

| Tập | Cá thể | Nhóm gia đình | Cặp KING gần |
| --- | --- | --- | --- |
| Train | 2.561 | 1.480 | 1.019 |
| Test | 641 | 369 | 251 |

| Fold | Train | Validation | Population Train/Validation | Nhóm trùng |
| --- | --- | --- | --- | --- |
| 1 | 2049 | 512 | 26/26 | 0 |
| 2 | 2048 | 513 | 26/26 | 0 |
| 3 | 2049 | 512 | 26/26 | 0 |
| 4 | 2049 | 512 | 26/26 | 0 |
| 5 | 2049 | 512 | 26/26 | 0 |

| Bậc quan hệ | Train | Test | Khác tập |
| --- | --- | --- | --- |
| Bac_1 | 985 | 247 | 0 |
| Bac_2 | 34 | 4 | 0 |

## Kết luận

Không có nhóm gia đình trùng giữa Train và validation, cũng không có cặp KING bậc 1–2 nằm khác Train/Test. Mỗi fold có đủ 26 population. Đây là thiết kế chia dữ liệu ban đầu. Tập Test 641 mẫu về sau đã được dùng trong thiết kế hai cấp; vì vậy các đánh giá cuối trên tập này cần ghi rõ tính tái sử dụng.

## Bảng và mã đối chiếu

- [Train/Test](../../results/04_Train_Test_CV/tong_hop_train_test.csv)
- [CV](../../results/04_Train_Test_CV/thong_ke_cv_folds.csv)
- [KING khác tập](../../results/04_Train_Test_CV/kiem_chung_king_train_test.csv)
- [Mã chia mẫu](../../scripts/08_thiet_ke_thuc_nghiem)

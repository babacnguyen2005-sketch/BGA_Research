# Phân loại phân cấp và giải thích mô hình

## Phân loại phân cấp

Đã huấn luyện Global 5 và Flat 26, năm mô hình local và cơ chế định tuyến Global → Local. Dự đoán được tạo riêng cho từng Validation fold. Local được dự đoán cho toàn bộ mẫu Validation trước khi định tuyến.

| Mô hình | Accuracy CV | Macro F1 CV |
|---|---:|---:|
| Global 5 | 0,990629 | 0,989188 |
| Flat 26 | 0,642327 | 0,633759 |
| Hierarchical 26 | 0,735259 | 0,736306 |
| Oracle local (nhãn nhóm thật) | 0,740725 | 0,741716 |

Hierarchical cải thiện khoảng 0,10255 Macro F1 so với Flat. Khoảng 0,00541 Macro F1 giữa Oracle và Hierarchical là chênh lệch gắn với sai số định tuyến. Dùng panel riêng mỗi fold ở CV, sau đó tạo panel đồng thuận từ các fold và huấn luyện lại trên toàn Train.

## SHAP

Đã giải thích 7 mô hình CategoricalNB trên Train bằng SHAP interventional chính xác theo điểm log joint của từng lớp.

- Background là phân bố genotype thực nghiệm trên Train tương ứng từng mô hình.
- Lưu 57.000 dòng SNP theo lớp, top 20 SNP quan trọng theo lớp, 10 đóng góp lớn nhất cho dự đoán từng cá thể và ma trận đầy đủ đóng góp đối với lớp dự đoán.
- Xác minh cộng tính SHAP với atol = 10⁻⁸ và rtol = 10⁻¹⁰.
- Tương quan Spearman giữa độ lớn SHAP và điểm AIM đối với Global 5 là 0,7774, Flat 26 là 0,7946. Tương quan với điểm FS thay đổi giữa các cấp. Kết quả mô tả đóng góp vào điểm log joint, không phải trực tiếp điểm phần trăm xác suất.

Các kết quả trên dùng Train và Development CV. Tập Test đã từng được sử dụng ở bản chạy cũ hai cấp, sẽ được ghi rõ khi công bố đánh giá cuối.

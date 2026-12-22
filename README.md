# BGA Research — Phân loại nguồn gốc địa lý sinh học

Nghiên cứu xây dựng panel AIM-SNP từ 1000 Genomes Project (GRCh38), đánh giá các phương pháp lựa chọn SNP, Machine Learning, mô hình phân cấp và SHAP. Hồ sơ này gồm kết quả tổng hợp đã chạy, mã nguồn nghiên cứu và danh sách panel đã chọn.

## Web Demo BGA Atlas

Ứng dụng phân tích SNP/VCF có bản demo tĩnh và chế độ tra cứu SNP tùy chọn trên VCF nguồn. [Hướng dẫn chạy và kiểm thử](website/README.md).

## Bắt đầu xem hồ sơ

- [Báo cáo tổng hợp](reports/tong_hop.md)
- [Cấu hình tối ưu](results/toi_uu/cau_hinh_chon.json)
- [7 panel SNP tối ưu](results/phan_cap/README.md)
- [Kết quả Test](results/danh_gia/metrics_test.csv)
- [Giải thích SHAP](results/giai_thich/README.md)
- [Hướng dẫn tái lập](reports/huong_dan_tai_lap.md)
- [Danh mục kết quả](danh_muc_ket_qua.csv)

## Kết quả chính

| Mô hình | Macro F1 CV | Macro F1 Test |
|---|---:|---:|
| Global 5 | 0,989188 | 0,986232 |
| Flat 26 | 0,633759 | 0,632338 |
| Hierarchical 26 | 0,736306 | 0,745714 |

Cấu hình chung dùng GST, Top 0,5%, LD 500 kb/r² = 0,5, Top riêng, ANOVA_XGB_gain và Categorical Naive Bayes với alpha 0,3. Mỗi cấp dùng panel 1.000 SNP riêng, tổng cộng 6.722 SNP khác nhau trên 7 panel. Mô hình phân cấp dùng 5.966 SNP khác nhau trong 6 panel điều hướng và local.

## Cấu trúc hồ sơ

- `scripts/` chứa mã nguồn các bước nghiên cứu từ kiểm chứng dữ liệu đến tối ưu, phân cấp, SHAP và đánh giá cuối.
- `data/processed/` chứa các bảng đầu vào nhẹ, bảng tổng hợp và checkpoint để đối chiếu.
- `results/` chứa bảng kết quả theo công đoạn, panel SNP, thống kê và ma trận nhầm lẫn.
- `reports/` chứa báo cáo và hình ảnh kết quả.
- `danh_muc_ket_qua.csv` dẫn đến vị trí lưu của từng bảng. Các bản sao trùng SHA-256 giữa thư mục dữ liệu và kết quả được gộp lại thành một tệp.
- `manifest.csv` lưu kích thước và SHA-256 của từng tệp trong hồ sơ này.

## Tái lập và giới hạn

Bộ dữ liệu đầy đủ, genotype, model đã huấn luyện, kết quả theo từng cá thể, danh sách Train/Test và các tệp trung gian dung lượng lớn được lưu tại máy nghiên cứu. Những tệp này cần thiết nếu muốn chạy lại toàn bộ pipeline. Hồ sơ đang nộp dùng để xem phương pháp, cấu hình và kết quả tổng hợp. Checkpoint tham chiếu đường dẫn và SHA-256 của dữ liệu gốc tại máy nghiên cứu. Bản xuất Git đã gộp bảng thống kê trùng nội dung, đổi tên một số tài liệu và giữ 7 panel tối ưu ở dạng CSV có các trường VCF. Các script tái lập vẫn dùng dữ liệu và tên tệp nguyên gốc tại bga-analysis.

Các so sánh CV thuộc giai đoạn phát triển. Tập Test 641 mẫu đã từng được dùng trong thiết kế hai cấp trước đó. Jaccard panel giữa các fold trung bình 0,1871. Cần đánh giá bổ sung trên nguồn dữ liệu độc lập nếu muốn kết luận về khả năng khái quát hóa.

Nguồn dữ liệu 1000 Genomes Project: https://www.internationalgenome.org/

Liên kết kho GitHub đang sử dụng có trong `GitHub_Link.txt`. Hồ sơ này là bản cập nhật cục bộ, có thể mới hơn nội dung đang công bố trực tuyến.

## Kiểm chứng bổ sung

- [Phương pháp chọn đặc trưng](reports/so_sanh_feature_selection.md)
- [Chuẩn bị và đánh giá AIM](reports/so_sanh_phuong_phap_aim.md)
- [Baseline](reports/01_thiet_ke_va_baseline.md)
- [Thử nghiệm bổ sung](reports/kiem_chung_bo_sung.md)
- [Manifest panel](results/bo_sung/manifest_panel.csv)

Phần 10–12 nằm trong scripts/nghien_cuu_cuoi và kết quả trong results. Kết quả bổ sung dùng Development CV và bootstrap dự đoán đã lưu. Full nested CV và đánh giá ngoài vẫn còn cần thực hiện.

## Báo cáo các giai đoạn đầu

- Phần 1. [Kiểm chứng dữ liệu đầu vào](reports/giai_doan_dau/kiem_chung_du_lieu.md)
- Phần 2. [Metadata và phân nhóm gia đình](reports/giai_doan_dau/phan_nhom_gia_dinh.md)
- Phần 3. [Chuẩn hóa panel SNP tham chiếu](reports/giai_doan_dau/panel_tham_chieu.md)
- Phần 4. [Thiết kế Train, Test và cross-validation](reports/giai_doan_dau/chia_train_test_cv.md)
- Phần 5. [Chuẩn bị genotype Train](reports/giai_doan_dau/chuan_bi_genotype.md)
- Phần 6. [Kiểm soát chất lượng SNP](reports/giai_doan_dau/kiem_soat_chat_luong.md)
- Phần 7. [Tính điểm và lựa chọn AIM-SNP](reports/giai_doan_dau/lua_chon_aim_snp.md)
- Phần 8. [Đánh giá baseline Machine Learning](reports/giai_doan_dau/danh_gia_may_hoc.md)

## Kết quả kiểm chứng bổ sung

- [Báo cáo bổ sung](reports/kiem_chung_bo_sung.md) gồm bootstrap CI 95%, so sánh cùng ngân sách 1.000 SNP, khảo sát K=1.500–3.000 và tuning NB trên cùng lưới.
- Macro F1 trung bình fold khi chia sẻ 1.000 SNP: Flat 0,633759, phân cấp 0,632359. K=3.000 đạt 0,780989 so với K=1.000 đạt 0,761621 trong hậu kiểm.
- NB tuned trên panel tối ưu đạt 0,761621; AIM_In cùng K đạt 0,686423. Cohort độc lập, nested CV toàn pipeline, tuning KNN/DT/XGB và xác minh rsID là việc còn lại. Test lịch sử đã tái sử dụng, nguồn thô 9.3 chưa đầy đủ.

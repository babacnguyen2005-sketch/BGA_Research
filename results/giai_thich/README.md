# SHAP và giải thích mô hình

SHAP được tính chính xác trên log joint score của Categorical Naive Bayes, với phân bố genotype của Train làm background.

- [shap_theo_lop.csv](shap_theo_lop.csv) — đầy đủ 57.000 dòng SNP–lớp, gồm `Cap`, `Class`, `VariantID`, `MeanAbsSHAP`, `MeanSHAP`.
- [snp_quan_trong.csv](snp_quan_trong.csv) — 20 SNP có MeanAbsSHAP cao nhất cho mỗi lớp.
- [doi_chieu_aim_fs.csv](doi_chieu_aim_fs.csv) — tương quan Spearman của SHAP với điểm AIM và Feature Selection.
- [Mã tính SHAP](../../scripts/nghien_cuu_cuoi/giai_thich_mo_hinh.py).
- [Phân cấp và SHAP](../../reports/phan_cap_va_shap.md).

`MeanAbsSHAP` biểu thị độ lớn đóng góp trung bình. Dấu của SHAP trên từng mẫu cho biết SNP làm tăng hoặc giảm log joint score của lớp đang xét. Các kết quả theo từng cá thể được lưu tại máy nghiên cứu.

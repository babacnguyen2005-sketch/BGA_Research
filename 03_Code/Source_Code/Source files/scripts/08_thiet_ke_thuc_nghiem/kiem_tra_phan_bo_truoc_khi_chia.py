
from pathlib import Path
import pandas as pd


# 1. Xác định thư mục gốc dự án
def tim_thu_muc_goc():
    for thu_muc in Path(__file__).resolve().parents:
        if all((thu_muc / ten).is_dir()
               for ten in ["data", "configs", "scripts", "metadata"]):
            return thu_muc
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án.")


thu_muc_goc = tim_thu_muc_goc()
file_metadata = (
    thu_muc_goc / "data/processed/metadata_3202_king_groups.csv"
)

# 2. Đọc và kiểm chứng metadata
du_lieu = pd.read_csv(
    file_metadata,
    dtype=str,
    keep_default_na=False
)

cac_cot_can_thiet = [
    "SampleID",
    "Population",
    "Superpopulation",
    "FamilyID",
    "FamilyGroup",
    "FamilyGroupFinal"
]

assert set(cac_cot_can_thiet).issubset(du_lieu.columns)
assert len(du_lieu) == 3202
assert du_lieu["SampleID"].nunique() == 3202
assert du_lieu["Population"].nunique() == 26
assert du_lieu["Superpopulation"].nunique() == 5
assert du_lieu["FamilyGroupFinal"].nunique() == 1849

for cot in cac_cot_can_thiet:
    assert not du_lieu[cot].str.strip().eq("").any(), cot

# Mỗi Population chỉ thuộc một Superpopulation
assert (
    du_lieu.groupby("Population")["Superpopulation"]
    .nunique().eq(1).all()
)

print("=== KIỂM TRA METADATA ===")
print("Số cá thể:", len(du_lieu))
print("Số Population:", du_lieu["Population"].nunique())
print("Số Superpopulation:", du_lieu["Superpopulation"].nunique())
print("Số nhóm gia đình:", du_lieu["FamilyGroupFinal"].nunique())
print("Kiểm chứng metadata: ĐẠT")

# 3. Tính kích thước từng nhóm gia đình
kich_thuoc_nhom = (
    du_lieu.groupby("FamilyGroupFinal")
    .size()
)

du_lieu["Kich_thuoc_nhom"] = (
    du_lieu["FamilyGroupFinal"].map(kich_thuoc_nhom)
)

du_lieu["Singleton"] = (
    du_lieu["Kich_thuoc_nhom"] == 1
).astype(int)

du_lieu["Nhom_nhieu_thanh_vien"] = (
    du_lieu["Kich_thuoc_nhom"] > 1
).astype(int)

print("\n=== CẤU TRÚC NHÓM GIA ĐÌNH ===")
print("Số nhóm singleton:", (kich_thuoc_nhom == 1).sum())
print("Số nhóm nhiều thành viên:", (kich_thuoc_nhom > 1).sum())
print("Số cá thể singleton:", du_lieu["Singleton"].sum())
print("Số cá thể thuộc nhóm nhiều thành viên:",
      du_lieu["Nhom_nhieu_thanh_vien"].sum())
print("Kích thước nhóm lớn nhất:", kich_thuoc_nhom.max())

print("\nKích thước nhóm | Số nhóm")
print(kich_thuoc_nhom.value_counts().sort_index().to_string())

# 4. Hàm thống kê theo cấp quần thể
def thong_ke_phan_bo(cac_cot_nhom):
    bang = (
        du_lieu.groupby(cac_cot_nhom)
        .agg(
            So_ca_the=("SampleID", "size"),
            So_nhom_gia_dinh=("FamilyGroupFinal", "nunique"),
            So_ca_the_singleton=("Singleton", "sum"),
            So_ca_the_nhom_nhieu_thanh_vien=(
                "Nhom_nhieu_thanh_vien", "sum"
            ),
            Nhom_lon_nhat=("Kich_thuoc_nhom", "max")
        )
        .reset_index()
    )

    bang["Ty_le_ca_the_pct"] = (
        100 * bang["So_ca_the"] / len(du_lieu)
    ).round(2)

    bang["Ty_le_singleton_pct"] = (
        100 * bang["So_ca_the_singleton"] / bang["So_ca_the"]
    ).round(2)

    bang["So_ca_the_moi_nhom_TB"] = (
        bang["So_ca_the"] / bang["So_nhom_gia_dinh"]
    ).round(2)

    return bang

# 5. Thống kê theo Superpopulation và Population
bang_superpop = thong_ke_phan_bo(["Superpopulation"])
bang_pop = thong_ke_phan_bo(["Superpopulation", "Population"])

assert bang_superpop["So_ca_the"].sum() == 3202
assert bang_pop["So_ca_the"].sum() == 3202

print("\n=== PHÂN BỐ THEO SUPERPOPULATION ===")
print(bang_superpop.to_string(index=False))

print("\n=== PHÂN BỐ THEO POPULATION ===")
print(bang_pop.to_string(index=False))

# 6. Tìm nhóm gia đình chứa nhiều Population
thong_ke_nhom = (
    du_lieu.groupby("FamilyGroupFinal")
    .agg(
        So_ca_the=("SampleID", "size"),
        So_population=("Population", "nunique"),
        So_superpopulation=("Superpopulation", "nunique")
    )
    .reset_index()
)

nhom_khac_pop = thong_ke_nhom[
    thong_ke_nhom["So_population"] > 1
]

nhom_khac_superpop = thong_ke_nhom[
    thong_ke_nhom["So_superpopulation"] > 1
]

print("\n=== NHÓM GIA ĐÌNH KHÁC POPULATION ===")
print("Số nhóm chứa nhiều Population:", len(nhom_khac_pop))
print("Số nhóm chứa nhiều Superpopulation:", len(nhom_khac_superpop))

chi_tiet_nhom_khac_pop = du_lieu[
    du_lieu["FamilyGroupFinal"].isin(
        nhom_khac_pop["FamilyGroupFinal"]
    )
][[
    "SampleID",
    "Population",
    "Superpopulation",
    "FamilyGroupFinal",
    "Kich_thuoc_nhom"
]].sort_values(["FamilyGroupFinal", "Population", "SampleID"])

print(chi_tiet_nhom_khac_pop.to_string(index=False))

# 7. Xác định Population có ít nhóm gia đình nhất
bang_it_nhom = bang_pop.sort_values(
    ["So_nhom_gia_dinh", "So_ca_the"]
)

print("\n=== 10 POPULATION CÓ ÍT NHÓM GIA ĐÌNH NHẤT ===")
print(
    bang_it_nhom[[
        "Superpopulation",
        "Population",
        "So_ca_the",
        "So_nhom_gia_dinh",
        "Nhom_lon_nhat"
    ]].head(10).to_string(index=False)
)

# 8. Đánh giá sơ bộ điều kiện chia fold
print("\n=== KHẢ NĂNG CHIA CROSS-VALIDATION SƠ BỘ ===")

for so_fold in [3, 5, 10]:
    so_pop_dat = (
        bang_pop["So_nhom_gia_dinh"] >= so_fold
    ).sum()

    print(
        f"{so_fold}-fold:",
        f"{so_pop_dat}/26 Population có ít nhất",
        f"{so_fold} nhóm gia đình"
    )

print("Số nhóm nhỏ nhất trong một Population:",
      bang_pop["So_nhom_gia_dinh"].min())

# 9. Đối chiếu tổng số nhóm giữa các cấp
print("\n=== ĐỐI CHIẾU SỐ NHÓM GIA ĐÌNH ===")
print("Tổng nhóm duy nhất:", len(kich_thuoc_nhom))
print("Tổng nhóm tính theo Superpopulation:",
      bang_superpop["So_nhom_gia_dinh"].sum())
print("Tổng nhóm tính theo Population:",
      bang_pop["So_nhom_gia_dinh"].sum())

# 10. Lưu kết quả kiểm tra
thu_muc_dau_ra = thu_muc_goc / "data/processed/splits"
thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)

cac_bang = {
    "phan_bo_superpopulation.csv": bang_superpop,
    "phan_bo_population.csv": bang_pop,
    "thong_ke_nhom_gia_dinh.csv": thong_ke_nhom,
    "nhom_gia_dinh_khac_population.csv": chi_tiet_nhom_khac_pop
}

for ten_file, bang in cac_bang.items():
    bang.to_csv(
        thu_muc_dau_ra / ten_file,
        index=False,
        encoding="utf-8-sig"
    )

print("\n=== KẾT LUẬN ===")
print("Kiểm tra phân bố: HOÀN THÀNH")
print("Thư mục kết quả:", thu_muc_dau_ra)
print("Không thay đổi metadata gốc.")
print("Chưa chia Train/Test.")
print("Chưa tạo Cross-validation folds.")

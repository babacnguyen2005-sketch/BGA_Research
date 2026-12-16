
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


# 1. Xác định thư mục gốc
def tim_thu_muc_goc():
    for thu_muc in Path(__file__).resolve().parents:
        if all((thu_muc / ten).is_dir()
               for ten in ["data", "configs", "scripts", "metadata"]):
            return thu_muc
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án.")


thu_muc_goc = tim_thu_muc_goc()
thu_muc_dau_ra = thu_muc_goc / "data/processed/splits"

# 2. Đọc metadata và cố định thứ tự mẫu
du_lieu = pd.read_csv(
    thu_muc_goc / "data/processed/metadata_3202_king_groups.csv",
    dtype=str,
    keep_default_na=False
)

du_lieu = du_lieu.sort_values("SampleID").reset_index(drop=True)

assert len(du_lieu) == 3202
assert du_lieu["SampleID"].nunique() == 3202
assert du_lieu["Population"].nunique() == 26
assert du_lieu["FamilyGroupFinal"].nunique() == 1849

nhan = du_lieu["Population"]
nhom = du_lieu["FamilyGroupFinal"]

# X giả vì thuật toán chỉ cần nhãn và nhóm
X = np.zeros((len(du_lieu), 1))

tong_theo_pop = nhan.value_counts().sort_index()

ty_le_muc_tieu = 0.20
so_fold = 5
danh_sach_seed = range(20)

print("=== CẤU HÌNH THỬ NGHIỆM ===")
print("scikit-learn:", sklearn.__version__)
print("Số cá thể:", len(du_lieu))
print("Số nhóm gia đình:", nhom.nunique())
print("Nhãn stratification: Population")
print("Group: FamilyGroupFinal")
print("Số fold:", so_fold)
print("Số random seed:", len(danh_sach_seed))
print("Tỷ lệ Test mục tiêu: 20%")

# 3. Hàm đánh giá phương án chia
def danh_gia_phuong_an(chi_so_train, chi_so_test):
    train = du_lieu.iloc[chi_so_train]
    test = du_lieu.iloc[chi_so_test]

    mau_trung = len(
        set(train["SampleID"]) & set(test["SampleID"])
    )

    nhom_trung = len(
        set(train["FamilyGroupFinal"])
        & set(test["FamilyGroupFinal"])
    )

    assert mau_trung == 0
    assert nhom_trung == 0
    assert len(train) + len(test) == len(du_lieu)

    so_test_theo_pop = (
        test["Population"].value_counts()
        .reindex(tong_theo_pop.index, fill_value=0)
    )

    ty_le_test_theo_pop = so_test_theo_pop / tong_theo_pop

    do_lech = (
        ty_le_test_theo_pop - ty_le_muc_tieu
    ).abs()

    ty_le_test = len(test) / len(du_lieu)

    nhom_train_theo_pop = (
        train.groupby("Population")["FamilyGroupFinal"]
        .nunique()
        .reindex(tong_theo_pop.index, fill_value=0)
    )

    dat_nguong = (
        train["Population"].nunique() == 26
        and test["Population"].nunique() == 26
        and 0.19 <= ty_le_test <= 0.21
        and ty_le_test_theo_pop.between(0.15, 0.25).all()
        and nhom_train_theo_pop.min() >= 5
    )

    return {
        "So_train": len(train),
        "So_test": len(test),
        "So_nhom_train": train["FamilyGroupFinal"].nunique(),
        "So_nhom_test": test["FamilyGroupFinal"].nunique(),
        "Population_train": train["Population"].nunique(),
        "Population_test": test["Population"].nunique(),
        "Mau_trung": mau_trung,
        "Nhom_trung": nhom_trung,
        "Ty_le_test_pct": ty_le_test * 100,
        "Ty_le_pop_min_pct": ty_le_test_theo_pop.min() * 100,
        "Ty_le_pop_max_pct": ty_le_test_theo_pop.max() * 100,
        "Do_lech_max_pp": do_lech.max() * 100,
        "Do_lech_TB_pp": do_lech.mean() * 100,
        "Do_lech_test_pp": abs(ty_le_test - 0.20) * 100,
        "So_nhom_train_pop_min": nhom_train_theo_pop.min(),
        "Dat_nguong": bool(dat_nguong)
    }

# 4. Thử nghiệm 100 phương án
ket_qua = []
cac_phuong_an = {}

print("\n=== THỬ NGHIỆM GROUP-AWARE SPLIT ===")

for seed in danh_sach_seed:
    bo_chia = StratifiedGroupKFold(
        n_splits=so_fold,
        shuffle=True,
        random_state=seed
    )

    for fold, (chi_so_train, chi_so_test) in enumerate(
        bo_chia.split(X, nhan, groups=nhom), start=1
    ):
        thong_ke = danh_gia_phuong_an(
            chi_so_train, chi_so_test
        )

        ket_qua.append({
            "Seed": seed,
            "Fold": fold,
            **thong_ke
        })

        cac_phuong_an[(seed, fold)] = (
            chi_so_train.copy(),
            chi_so_test.copy()
        )

    print(f"Seed {seed}: đã đánh giá {so_fold} phương án")

# 5. Xếp hạng các phương án
bang_ket_qua = pd.DataFrame(ket_qua)

assert len(bang_ket_qua) == 100

bang_ket_qua = bang_ket_qua.sort_values(
    [
        "Dat_nguong",
        "Do_lech_max_pp",
        "Do_lech_TB_pp",
        "Do_lech_test_pp",
        "Seed",
        "Fold"
    ],
    ascending=[False, True, True, True, True, True]
).reset_index(drop=True)

bang_ket_qua.insert(
    0, "Xep_hang", range(1, len(bang_ket_qua) + 1)
)

print("\n=== TỔNG HỢP PHƯƠNG ÁN ===")
print("Tổng số phương án:", len(bang_ket_qua))
print("Số phương án đạt ngưỡng:",
      bang_ket_qua["Dat_nguong"].sum())

cac_cot_hien_thi = [
    "Xep_hang", "Seed", "Fold",
    "So_train", "So_test",
    "Ty_le_test_pct",
    "Do_lech_max_pp",
    "Do_lech_TB_pp",
    "Dat_nguong"
]

print("\n=== 10 PHƯƠNG ÁN TỐT NHẤT ===")
print(
    bang_ket_qua[cac_cot_hien_thi]
    .head(10).round(4).to_string(index=False)
)

# 6. Lấy phương án tốt nhất
tot_nhat = bang_ket_qua.iloc[0]
seed_tot_nhat = int(tot_nhat["Seed"])
fold_tot_nhat = int(tot_nhat["Fold"])

chi_so_train, chi_so_test = cac_phuong_an[
    (seed_tot_nhat, fold_tot_nhat)
]

train = du_lieu.iloc[chi_so_train]
test = du_lieu.iloc[chi_so_test]

print("\n=== PHƯƠNG ÁN TỐT NHẤT ===")

for cot in bang_ket_qua.columns:
    gia_tri = tot_nhat[cot]
    if isinstance(gia_tri, (float, np.floating)):
        gia_tri = round(gia_tri, 4)
    print(f"{cot}: {gia_tri}")

# 7. Thống kê phân bố Train/Test
def thong_ke_train_test(cot_nhom):
    tong = du_lieu.groupby(cot_nhom)["SampleID"].size()
    so_train = train.groupby(cot_nhom)["SampleID"].size()
    so_test = test.groupby(cot_nhom)["SampleID"].size()

    bang = pd.DataFrame({
        "Tong_ca_the": tong,
        "Train": so_train,
        "Test": so_test,
        "Nhom_train": (
            train.groupby(cot_nhom)["FamilyGroupFinal"].nunique()
        ),
        "Nhom_test": (
            test.groupby(cot_nhom)["FamilyGroupFinal"].nunique()
        )
    }).fillna(0).astype(int)

    bang["Ty_le_test_pct"] = (
        100 * bang["Test"] / bang["Tong_ca_the"]
    ).round(2)

    bang["Do_lech_pp"] = (
        bang["Ty_le_test_pct"] - 20
    ).abs().round(2)

    return bang.reset_index()


bang_pop = thong_ke_train_test("Population")
bang_superpop = thong_ke_train_test("Superpopulation")

print("\n=== TRAIN/TEST THEO SUPERPOPULATION ===")
print(bang_superpop.to_string(index=False))

print("\n=== TRAIN/TEST THEO POPULATION ===")
print(bang_pop.to_string(index=False))

# 8. Kiểm tra riêng nhóm FG1061
phan_chia = du_lieu[[
    "SampleID", "Population",
    "Superpopulation", "FamilyGroupFinal"
]].copy()

phan_chia["Tap_du_kien"] = ""
phan_chia.loc[chi_so_train, "Tap_du_kien"] = "Train"
phan_chia.loc[chi_so_test, "Tap_du_kien"] = "Test"

assert phan_chia["Tap_du_kien"].ne("").all()
assert (
    phan_chia.groupby("FamilyGroupFinal")["Tap_du_kien"]
    .nunique().eq(1).all()
)

print("\n=== KIỂM TRA NHÓM FG1061 ===")
print(
    phan_chia[
        phan_chia["FamilyGroupFinal"] == "FG1061"
    ].to_string(index=False)
)

# 9. Lưu kết quả thử nghiệm
thu_muc_dau_ra.mkdir(parents=True, exist_ok=True)

cac_bang = {
    "thu_nghiem_100_phuong_an_split.csv": bang_ket_qua,
    "phan_bo_test_du_kien_population.csv": bang_pop,
    "phan_bo_test_du_kien_superpopulation.csv": bang_superpop,
    "chia_du_lieu_du_kien.csv": phan_chia
}

for ten_file, bang in cac_bang.items():
    bang.to_csv(
        thu_muc_dau_ra / ten_file,
        index=False,
        encoding="utf-8-sig"
    )

# 10. Kết luận
print("\n=== KẾT LUẬN ===")

if bool(tot_nhat["Dat_nguong"]):
    print("Đã tìm được phương án đạt các ngưỡng đề xuất.")
else:
    print("Chưa có phương án đạt toàn bộ ngưỡng.")
    print("Không sử dụng phương án dự kiến làm split chính thức.")

print("Random seed tốt nhất:", seed_tot_nhat)
print("Fold tốt nhất:", fold_tot_nhat)
print("Không sử dụng genotype hoặc kết quả ML.")
print("Không thay đổi metadata gốc.")
print("Chưa cố định Train/Test chính thức.")
print("Chưa tạo Cross-validation folds chính thức.")

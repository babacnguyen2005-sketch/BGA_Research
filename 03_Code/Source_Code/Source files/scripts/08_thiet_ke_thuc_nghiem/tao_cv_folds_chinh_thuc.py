
from pathlib import Path
import hashlib
import json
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
thu_muc_split = thu_muc_goc / "data/processed/splits"
file_split = thu_muc_split / "chia_train_test.csv"
file_king = thu_muc_goc / "data/processed/king/cac_cap_king_gan.csv"

def tinh_sha256(duong_dan):
    return hashlib.sha256(duong_dan.read_bytes()).hexdigest()

# 2. Kiểm chứng dữ liệu đầu vào
cau_hinh_split = json.loads(
    (thu_muc_split / "cau_hinh_split.json").read_text(encoding="utf-8")
)

bao_cao_king = json.loads(
    (thu_muc_split / "bao_cao_kiem_chung_train_test.json")
    .read_text(encoding="utf-8")
)

assert bao_cao_king["Trang_thai"] == "DAT"
assert bao_cao_king["So_cap_king_khac_tap"] == 0

assert tinh_sha256(file_split) == (
    cau_hinh_split["SHA256_file_dau_ra"]["chia_train_test.csv"]
)
assert tinh_sha256(file_king) == bao_cao_king["SHA256_file_king"]

phan_chia = pd.read_csv(
    file_split, dtype=str, keep_default_na=False
)

assert len(phan_chia) == 3202
assert phan_chia["SampleID"].nunique() == 3202
assert set(phan_chia["Tap"]) == {"Train", "Test"}

train = phan_chia[phan_chia["Tap"] == "Train"].copy()
test = phan_chia[phan_chia["Tap"] == "Test"].copy()

train = train.sort_values("SampleID").reset_index(drop=True)

assert len(train) == 2561
assert len(test) == 641
assert train["FamilyGroupFinal"].nunique() == 1480
assert train["Population"].nunique() == 26
assert not set(train["SampleID"]) & set(test["SampleID"])
assert not set(train["FamilyGroupFinal"]) & set(test["FamilyGroupFinal"])

print("=== DỮ LIỆU CROSS-VALIDATION ===")
print("scikit-learn:", sklearn.__version__)
print("Số cá thể Train:", len(train))
print("Số nhóm gia đình:", train["FamilyGroupFinal"].nunique())
print("Số cá thể Test được giữ riêng:", len(test))

# 3. Chuẩn bị tham số
so_fold = 5
ty_le_muc_tieu = 1 / so_fold

X = np.zeros((len(train), 1))
nhan = train["Population"]
nhom = train["FamilyGroupFinal"]

tong_theo_pop = nhan.value_counts().sort_index()

# 4. Hàm tạo và đánh giá một bộ 5 fold
def danh_gia_bo_fold(seed):
    bo_chia = StratifiedGroupKFold(
        n_splits=so_fold,
        shuffle=True,
        random_state=seed
    )

    gan_fold = np.zeros(len(train), dtype=int)
    cac_do_lech = []
    cac_ty_le_val = []
    dat_nguong = True

    for fold, (idx_train, idx_val) in enumerate(
        bo_chia.split(X, nhan, groups=nhom), start=1
    ):
        tap_train = train.iloc[idx_train]
        tap_val = train.iloc[idx_val]

        assert not (
            set(tap_train["FamilyGroupFinal"])
            & set(tap_val["FamilyGroupFinal"])
        )
        assert not set(idx_train) & set(idx_val)
        assert len(idx_train) + len(idx_val) == len(train)
        assert np.all(gan_fold[idx_val] == 0)

        gan_fold[idx_val] = fold

        so_val_theo_pop = (
            tap_val["Population"].value_counts()
            .reindex(tong_theo_pop.index, fill_value=0)
        )

        ty_le_val_pop = so_val_theo_pop / tong_theo_pop
        ty_le_val = len(tap_val) / len(train)

        do_lech = (ty_le_val_pop - ty_le_muc_tieu).abs()
        cac_do_lech.extend(do_lech.tolist())
        cac_ty_le_val.append(ty_le_val)

        nhom_train_pop = (
            tap_train.groupby("Population")["FamilyGroupFinal"]
            .nunique().reindex(tong_theo_pop.index, fill_value=0)
        )

        dat_fold = (
            tap_train["Population"].nunique() == 26
            and tap_val["Population"].nunique() == 26
            and 0.18 <= ty_le_val <= 0.22
            and ty_le_val_pop.between(0.15, 0.25).all()
            and nhom_train_pop.min() >= 3
        )

        dat_nguong = dat_nguong and dat_fold

    assert set(gan_fold) == set(range(1, so_fold + 1))

    kiem_tra_nhom = pd.DataFrame({
        "Nhom": nhom,
        "Fold": gan_fold
    })

    assert (
        kiem_tra_nhom.groupby("Nhom")["Fold"]
        .nunique().eq(1).all()
    )

    return {
        "Seed": seed,
        "Dat_nguong": bool(dat_nguong),
        "Do_lech_pop_max_pp": 100 * float(max(cac_do_lech)),
        "Do_lech_pop_TB_pp": 100 * float(np.mean(cac_do_lech)),
        "Do_lech_kich_thuoc_max_pp": 100 * max(
            abs(r - ty_le_muc_tieu) for r in cac_ty_le_val
        )
    }, gan_fold

# 5. Thử nghiệm 20 bộ Cross-validation
ket_qua = []
cac_bo_fold = {}

print("\n=== THỬ NGHIỆM 20 BỘ CROSS-VALIDATION ===")

for seed in range(20):
    thong_ke, gan_fold = danh_gia_bo_fold(seed)
    ket_qua.append(thong_ke)
    cac_bo_fold[seed] = gan_fold

bang_xep_hang = pd.DataFrame(ket_qua).sort_values(
    [
        "Dat_nguong",
        "Do_lech_pop_max_pp",
        "Do_lech_pop_TB_pp",
        "Do_lech_kich_thuoc_max_pp",
        "Seed"
    ],
    ascending=[False, True, True, True, True]
).reset_index(drop=True)

print(bang_xep_hang.round(4).to_string(index=False))
print("\nSố bộ CV đạt ngưỡng:", bang_xep_hang["Dat_nguong"].sum())

tot_nhat = bang_xep_hang.iloc[0]

if not bool(tot_nhat["Dat_nguong"]):
    raise RuntimeError("Chưa tìm được bộ CV đạt toàn bộ yêu cầu.")

seed_tot_nhat = int(tot_nhat["Seed"])
train["CV_Fold"] = cac_bo_fold[seed_tot_nhat]

print("Random seed được chọn:", seed_tot_nhat)

# 6. Kiểm chứng từng fold
bao_cao_fold = []
bao_cao_pop = []

print("\n=== KIỂM CHỨNG 5 FOLD ===")

for fold in range(1, so_fold + 1):
    tap_train = train[train["CV_Fold"] != fold]
    tap_val = train[train["CV_Fold"] == fold]

    nhom_trung = (
        set(tap_train["FamilyGroupFinal"])
        & set(tap_val["FamilyGroupFinal"])
    )

    assert not nhom_trung
    assert len(tap_train) + len(tap_val) == 2561
    assert tap_train["Population"].nunique() == 26
    assert tap_val["Population"].nunique() == 26
    assert tap_train["Superpopulation"].nunique() == 5
    assert tap_val["Superpopulation"].nunique() == 5

    bao_cao_fold.append({
        "Fold": fold,
        "So_train": len(tap_train),
        "So_validation": len(tap_val),
        "Nhom_train": tap_train["FamilyGroupFinal"].nunique(),
        "Nhom_validation": tap_val["FamilyGroupFinal"].nunique(),
        "Population_train": tap_train["Population"].nunique(),
        "Population_validation": tap_val["Population"].nunique(),
        "Nhom_trung": len(nhom_trung),
        "Ty_le_validation_pct": 100 * len(tap_val) / len(train)
    })

    for pop, tong in tong_theo_pop.items():
        n_train = int((tap_train["Population"] == pop).sum())
        n_val = int((tap_val["Population"] == pop).sum())

        bao_cao_pop.append({
            "Fold": fold,
            "Population": pop,
            "Tong": int(tong),
            "So_train": n_train,
            "So_validation": n_val,
            "Ty_le_validation_pct": 100 * n_val / tong
        })

bang_fold = pd.DataFrame(bao_cao_fold)
bang_pop = pd.DataFrame(bao_cao_pop)

assert bang_fold["So_validation"].sum() == 2561
assert bang_fold["Nhom_validation"].sum() == 1480
assert len(bang_pop) == 5 * 26

assert (
    train.groupby("FamilyGroupFinal")["CV_Fold"]
    .nunique().eq(1).all()
)

print(bang_fold.round(4).to_string(index=False))

# 7. Đối chiếu trực tiếp với KING
king = pd.read_csv(file_king)

assert len(king) == 1270
assert king["KINSHIP"].ge(0.0884).all()

mau_sang_fold = dict(zip(train["SampleID"], train["CV_Fold"]))
tap_test = set(test["SampleID"])

so_cap_train = 0
so_cap_test = 0
so_cap_khac_fold = 0
so_cap_khac_tap = 0

for mau1, mau2 in zip(king["IID1"], king["IID2"]):
    if mau1 in mau_sang_fold and mau2 in mau_sang_fold:
        so_cap_train += 1
        if mau_sang_fold[mau1] != mau_sang_fold[mau2]:
            so_cap_khac_fold += 1

    elif mau1 in tap_test and mau2 in tap_test:
        so_cap_test += 1

    else:
        so_cap_khac_tap += 1

assert so_cap_train == 1019
assert so_cap_test == 251
assert so_cap_khac_fold == 0
assert so_cap_khac_tap == 0

print("\n=== ĐỐI CHIẾU KING ===")
print("Cặp KING trong Train:", so_cap_train)
print("Cặp KING khác CV fold:", so_cap_khac_fold)
print("Cặp KING khác Train/Test:", so_cap_khac_tap)
print("Cá thể Test xuất hiện trong CV:",
      len(set(train["SampleID"]) & tap_test))

# 8. Chuẩn bị file chính thức
cac_cot = [
    "SampleID", "Population", "Superpopulation",
    "FamilyGroupFinal", "CV_Fold"
]

cac_bang = {
    "cv_folds.csv": train[cac_cot],
    "bao_cao_cv_folds.csv": bang_fold,
    "phan_bo_cv_population.csv": bang_pop,
    "thu_nghiem_cv_seeds.csv": bang_xep_hang
}

noi_dung = {
    ten: bang.to_csv(
        index=False, lineterminator="\n"
    ).encode("utf-8-sig")
    for ten, bang in cac_bang.items()
}

cau_hinh_cv = {
    "Phuong_phap": "StratifiedGroupKFold",
    "So_fold": so_fold,
    "Random_seed": seed_tot_nhat,
    "So_seed_da_thu": 20,
    "So_ca_the": len(train),
    "So_nhom_gia_dinh": int(nhom.nunique()),
    "Nhan_stratification": "Population",
    "Group": "FamilyGroupFinal",
    "Phien_ban_sklearn": sklearn.__version__,
    "Nguong_ty_le_validation": [0.18, 0.22],
    "Nguong_ty_le_validation_population": [0.15, 0.25],
    "So_nhom_train_pop_toi_thieu": 3,
    "So_cap_king_khac_fold": so_cap_khac_fold,
    "SHA256_train_test": tinh_sha256(file_split),
    "SHA256_king": tinh_sha256(file_king),
    "SHA256_file_dau_ra": {
        ten: hashlib.sha256(data).hexdigest()
        for ten, data in noi_dung.items()
    }
}

noi_dung["cau_hinh_cv.json"] = json.dumps(
    cau_hinh_cv, indent=4, ensure_ascii=False
).encode("utf-8")

# 9. Không ghi đè nếu file chính thức đã thay đổi
for ten, data in noi_dung.items():
    duong_dan = thu_muc_split / ten
    if duong_dan.exists() and duong_dan.read_bytes() != data:
        raise RuntimeError(f"File đã tồn tại nhưng khác nội dung: {ten}")

# 10. Lưu kết quả
print("\n=== LƯU CROSS-VALIDATION FOLDS ===")

for ten, data in noi_dung.items():
    duong_dan = thu_muc_split / ten
    if not duong_dan.exists():
        duong_dan.write_bytes(data)
    assert duong_dan.read_bytes() == data
    print("Đã xác nhận:", ten)

print("\n=== KẾT LUẬN ===")
print("TẠO CROSS-VALIDATION FOLDS: THÀNH CÔNG")
print("Số fold:", so_fold)
print("Tổng cá thể validation qua 5 fold:", len(train))
print("Tổng nhóm gia đình:", nhom.nunique())
print("Cặp KING khác fold:", so_cap_khac_fold)
print("Không thay đổi Train/Test chính thức.")
print("Chưa lựa chọn AIM-SNP.")
print("Chưa huấn luyện Machine Learning.")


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

file_metadata = (
    thu_muc_goc / "data/processed/metadata_3202_king_groups.csv"
)
file_du_kien = thu_muc_split / "chia_du_lieu_du_kien.csv"
file_xep_hang = thu_muc_split / "thu_nghiem_100_phuong_an_split.csv"

# 2. Đọc kết quả thử nghiệm
xep_hang = pd.read_csv(file_xep_hang)
tot_nhat = xep_hang.iloc[0]

assert len(xep_hang) == 100
assert int(tot_nhat["Xep_hang"]) == 1
assert str(tot_nhat["Dat_nguong"]).lower() == "true"

seed = int(tot_nhat["Seed"])
fold = int(tot_nhat["Fold"])

assert seed == 2
assert fold == 2

print("=== PHƯƠNG ÁN ĐƯỢC LỰA CHỌN ===")
print("Random seed:", seed)
print("Fold:", fold)
print("scikit-learn:", sklearn.__version__)

# 3. Đọc metadata và split dự kiến
metadata = pd.read_csv(
    file_metadata, dtype=str, keep_default_na=False
)

du_kien = pd.read_csv(
    file_du_kien, dtype=str, keep_default_na=False
)

metadata = metadata.sort_values("SampleID").reset_index(drop=True)
du_kien = du_kien.sort_values("SampleID").reset_index(drop=True)

cac_cot = [
    "SampleID",
    "Population",
    "Superpopulation",
    "FamilyGroupFinal"
]

assert len(metadata) == 3202
assert metadata["SampleID"].nunique() == 3202
assert metadata["FamilyGroupFinal"].nunique() == 1849
assert len(du_kien) == 3202
assert du_kien["SampleID"].nunique() == 3202

# Kiểm tra split dự kiến vẫn khớp metadata
pd.testing.assert_frame_equal(
    metadata[cac_cot],
    du_kien[cac_cot]
)

assert set(du_kien["Tap_du_kien"]) == {"Train", "Test"}

print("\nMetadata và split dự kiến: KHỚP")

# 4. Tái tạo phương án Seed 2, Fold 2
bo_chia = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=seed
)

cac_fold = list(bo_chia.split(
    np.zeros((len(metadata), 1)),
    metadata["Population"],
    groups=metadata["FamilyGroupFinal"]
))

chi_so_train, chi_so_test = cac_fold[fold - 1]

tap_train_tai_tao = set(
    metadata.iloc[chi_so_train]["SampleID"]
)

tap_test_tai_tao = set(
    metadata.iloc[chi_so_test]["SampleID"]
)

# 5. Đối chiếu với phương án đã lưu
train = du_kien[
    du_kien["Tap_du_kien"] == "Train"
].copy()

test = du_kien[
    du_kien["Tap_du_kien"] == "Test"
].copy()

tap_train = set(train["SampleID"])
tap_test = set(test["SampleID"])

assert tap_train == tap_train_tai_tao
assert tap_test == tap_test_tai_tao

print("Tái tạo phương án chia: KHỚP 100%")

# 6. Kiểm chứng Train/Test
nhom_train = set(train["FamilyGroupFinal"])
nhom_test = set(test["FamilyGroupFinal"])

assert len(train) == 2561
assert len(test) == 641
assert len(nhom_train) == 1480
assert len(nhom_test) == 369

assert not (tap_train & tap_test)
assert not (nhom_train & nhom_test)
assert tap_train | tap_test == set(metadata["SampleID"])

assert train["Population"].nunique() == 26
assert test["Population"].nunique() == 26
assert train["Superpopulation"].nunique() == 5
assert test["Superpopulation"].nunique() == 5

assert (
    du_kien.groupby("FamilyGroupFinal")["Tap_du_kien"]
    .nunique().eq(1).all()
)

print("\n=== KIỂM CHỨNG TRAIN/TEST ===")
print("Số cá thể Train:", len(train))
print("Số cá thể Test:", len(test))
print("Số nhóm Train:", len(nhom_train))
print("Số nhóm Test:", len(nhom_test))
print("SampleID trùng:", len(tap_train & tap_test))
print("FamilyGroupFinal trùng:", len(nhom_train & nhom_test))

# 7. Chuẩn bị danh sách chính thức
chia_chinh_thuc = du_kien[cac_cot].copy()
chia_chinh_thuc["Tap"] = du_kien["Tap_du_kien"]

noi_dung = {
    "chia_train_test.csv": (
        chia_chinh_thuc.to_csv(
            index=False, lineterminator="\n"
        ).encode("utf-8-sig")
    ),
    "train_samples.txt": (
        "\n".join(sorted(tap_train)) + "\n"
    ).encode("utf-8"),
    "test_samples.txt": (
        "\n".join(sorted(tap_test)) + "\n"
    ).encode("utf-8")
}

# 8. Tạo mã SHA-256 để truy vết dữ liệu
def tinh_sha256(duong_dan):
    return hashlib.sha256(
        duong_dan.read_bytes()
    ).hexdigest()


cau_hinh = {
    "Phuong_phap": "StratifiedGroupKFold",
    "Nhom": "FamilyGroupFinal",
    "Nhan_stratification": "Population",
    "Random_seed": seed,
    "Fold": fold,
    "So_fold_thu_nghiem": 5,
    "So_phuong_an_da_thu": 100,
    "Ty_le_test_muc_tieu": 0.20,
    "So_ca_the_train": len(train),
    "So_ca_the_test": len(test),
    "So_nhom_train": len(nhom_train),
    "So_nhom_test": len(nhom_test),
    "Ty_le_test_thuc_te": len(test) / len(metadata),
    "Phien_ban_sklearn": sklearn.__version__,
    "SHA256_metadata": tinh_sha256(file_metadata),
    "SHA256_split_du_kien": tinh_sha256(file_du_kien),
    "SHA256_xep_hang": tinh_sha256(file_xep_hang),
    "SHA256_file_dau_ra": {
        ten: hashlib.sha256(du_lieu).hexdigest()
        for ten, du_lieu in noi_dung.items()
    }
}

noi_dung["cau_hinh_split.json"] = json.dumps(
    cau_hinh, indent=4, ensure_ascii=False
).encode("utf-8")

# 9. Kiểm tra trước khi ghi file
# Không cho phép ghi đè nếu nội dung khác
for ten_file, du_lieu in noi_dung.items():
    duong_dan = thu_muc_split / ten_file

    if duong_dan.exists():
        if duong_dan.read_bytes() != du_lieu:
            raise RuntimeError(
                f"File đã tồn tại nhưng khác nội dung: {duong_dan}"
            )

# 10. Lưu kết quả
print("\n=== LƯU TRAIN/TEST CHÍNH THỨC ===")

for ten_file, du_lieu in noi_dung.items():
    duong_dan = thu_muc_split / ten_file

    if not duong_dan.exists():
        duong_dan.write_bytes(du_lieu)

    assert duong_dan.read_bytes() == du_lieu

    print("Đã xác nhận:", ten_file)

print("\n=== KẾT LUẬN ===")
print("TẠO TRAIN/TEST CHÍNH THỨC: THÀNH CÔNG")
print("Train:", len(train), "cá thể")
print("Test:", len(test), "cá thể")
print("Tỷ lệ Test:", f"{100 * len(test) / len(metadata):.4f}%")
print("Không thay đổi metadata gốc.")
print("Không sử dụng genotype hoặc kết quả ML.")
print("Chưa đối chiếu trực tiếp các cặp KING.")
print("Chưa tạo Cross-validation folds nội bộ.")

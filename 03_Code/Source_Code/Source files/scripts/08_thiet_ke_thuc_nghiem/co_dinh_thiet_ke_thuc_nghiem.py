
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

# 1. Xác định thư mục gốc
def tim_thu_muc_goc():
    for thu_muc in Path(__file__).resolve().parents:
        if all((thu_muc / ten).is_dir()
               for ten in ["data", "configs", "scripts", "metadata"]):
            return thu_muc
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án.")

thu_muc_goc = tim_thu_muc_goc()
thu_muc_split = thu_muc_goc / "data/processed/splits"

# 2. Các hàm đọc dữ liệu
def doc_csv(duong_dan):
    with duong_dan.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def doc_json(duong_dan):
    return json.loads(duong_dan.read_text(encoding="utf-8"))

def tinh_sha256(duong_dan):
    return hashlib.sha256(duong_dan.read_bytes()).hexdigest()

# 3. Đọc cấu hình và báo cáo kiểm chứng
file_cau_hinh_split = thu_muc_split / "cau_hinh_split.json"
file_cau_hinh_cv = thu_muc_split / "cau_hinh_cv.json"
file_bao_cao_king = thu_muc_split / "bao_cao_kiem_chung_train_test.json"

cau_hinh_split = doc_json(file_cau_hinh_split)
cau_hinh_cv = doc_json(file_cau_hinh_cv)
bao_cao_king = doc_json(file_bao_cao_king)

assert cau_hinh_split["Random_seed"] == 2
assert cau_hinh_split["Fold"] == 2
assert cau_hinh_cv["Random_seed"] == 0
assert cau_hinh_cv["So_fold"] == 5
assert bao_cao_king["Trang_thai"] == "DAT"
assert bao_cao_king["So_cap_king_khac_tap"] == 0
assert cau_hinh_cv["So_cap_king_khac_fold"] == 0

# 4. Kiểm chứng SHA-256 của toàn bộ file đầu vào
file_metadata = (
    thu_muc_goc / "data/processed/metadata_3202_king_groups.csv"
)
file_king = (
    thu_muc_goc / "data/processed/king/cac_cap_king_gan.csv"
)

cac_file_kiem_tra = {
    file_metadata: cau_hinh_split["SHA256_metadata"],
    file_king: bao_cao_king["SHA256_file_king"],
    thu_muc_split / "chia_du_lieu_du_kien.csv":
        cau_hinh_split["SHA256_split_du_kien"],
    thu_muc_split / "thu_nghiem_100_phuong_an_split.csv":
        cau_hinh_split["SHA256_xep_hang"]
}

for cau_hinh in [cau_hinh_split, cau_hinh_cv]:
    for ten, ma_bam in cau_hinh["SHA256_file_dau_ra"].items():
        cac_file_kiem_tra[thu_muc_split / ten] = ma_bam

print("=== KIỂM CHỨNG TÍNH TOÀN VẸN ===")

for duong_dan, ma_bam in cac_file_kiem_tra.items():
    assert tinh_sha256(duong_dan) == ma_bam, duong_dan
    print(duong_dan.name, ": KHỚP")

assert tinh_sha256(
    thu_muc_split / "chia_train_test.csv"
) == cau_hinh_cv["SHA256_train_test"]

assert tinh_sha256(file_king) == cau_hinh_cv["SHA256_king"]

# 5. Đọc danh sách Train/Test và CV
phan_chia = doc_csv(thu_muc_split / "chia_train_test.csv")
cv = doc_csv(thu_muc_split / "cv_folds.csv")

assert len(phan_chia) == 3202
assert len(cv) == 2561

assert len({d["SampleID"] for d in phan_chia}) == 3202
assert len({d["SampleID"] for d in cv}) == 2561
assert {d["Tap"] for d in phan_chia} == {"Train", "Test"}

tap_train = {
    d["SampleID"] for d in phan_chia if d["Tap"] == "Train"
}

tap_test = {
    d["SampleID"] for d in phan_chia if d["Tap"] == "Test"
}

tap_cv = {d["SampleID"] for d in cv}

assert len(tap_train) == 2561
assert len(tap_test) == 641
assert not (tap_train & tap_test)
assert tap_cv == tap_train
assert not (tap_cv & tap_test)

mau_sang_split = {d["SampleID"]: d for d in phan_chia}

for dong in cv:
    goc = mau_sang_split[dong["SampleID"]]
    for cot in ["Population", "Superpopulation", "FamilyGroupFinal"]:
        assert dong[cot] == goc[cot]

# 6. Xuất danh sách mẫu của từng CV fold
noi_dung = {}
dem_validation = Counter()

print("\n=== CHUẨN BỊ DANH SÁCH MẪU CROSS-VALIDATION ===")

for fold in range(1, 6):
    train_fold = [
        d for d in cv if int(d["CV_Fold"]) != fold
    ]
    val_fold = [
        d for d in cv if int(d["CV_Fold"]) == fold
    ]

    mau_train = {d["SampleID"] for d in train_fold}
    mau_val = {d["SampleID"] for d in val_fold}

    nhom_train = {d["FamilyGroupFinal"] for d in train_fold}
    nhom_val = {d["FamilyGroupFinal"] for d in val_fold}

    assert not (mau_train & mau_val)
    assert not (nhom_train & nhom_val)
    assert mau_train | mau_val == tap_train
    assert not ((mau_train | mau_val) & tap_test)

    for tap in [train_fold, val_fold]:
        assert len({d["Population"] for d in tap}) == 26
        assert len({d["Superpopulation"] for d in tap}) == 5

    dem_validation.update(mau_val)

    noi_dung[f"cv_samples/fold_{fold}_train.txt"] = (
        "\n".join(sorted(mau_train)) + "\n"
    ).encode("utf-8")

    noi_dung[f"cv_samples/fold_{fold}_validation.txt"] = (
        "\n".join(sorted(mau_val)) + "\n"
    ).encode("utf-8")

    print(
        f"Fold {fold}:",
        f"Train = {len(mau_train)},",
        f"Validation = {len(mau_val)},",
        "Nhóm trùng = 0"
    )

assert set(dem_validation) == tap_train
assert all(n == 1 for n in dem_validation.values())

# 7. Kiểm chứng trực tiếp các cặp KING
king = doc_csv(file_king)
assert len(king) == 1270

mau_sang_fold = {
    d["SampleID"]: int(d["CV_Fold"]) for d in cv
}

dem_king = Counter()

for dong in king:
    mau1, mau2 = dong["IID1"], dong["IID2"]

    assert float(dong["KINSHIP"]) >= 0.0884

    tap1 = mau_sang_split[mau1]["Tap"]
    tap2 = mau_sang_split[mau2]["Tap"]

    assert tap1 == tap2, (mau1, mau2)

    dem_king[tap1] += 1

    if tap1 == "Train":
        assert mau_sang_fold[mau1] == mau_sang_fold[mau2]

assert dem_king["Train"] == 1019
assert dem_king["Test"] == 251

print("\n=== KIỂM CHỨNG KING ===")
print("Cặp KING trong Train:", dem_king["Train"])
print("Cặp KING trong Test:", dem_king["Test"])
print("Cặp KING khác tập hoặc khác fold: 0")

# 8. Tạo hồ sơ cố định thiết kế thực nghiệm
for duong_dan in [
    file_cau_hinh_split,
    file_cau_hinh_cv,
    file_bao_cao_king
]:
    cac_file_kiem_tra[duong_dan] = tinh_sha256(duong_dan)

thiet_ke = {
    "Trang_thai": "DA_CO_DINH",
    "GenomeBuild": "GRCh38",
    "So_ca_the": 3202,
    "So_nhom_gia_dinh": 1849,
    "So_population": 26,
    "So_superpopulation": 5,
    "Train": {
        "So_ca_the": 2561,
        "So_nhom_gia_dinh": 1480
    },
    "Test": {
        "So_ca_the": 641,
        "So_nhom_gia_dinh": 369
    },
    "Train_test_seed": 2,
    "Train_test_fold": 2,
    "CV_seed": 0,
    "So_CV_fold": 5,
    "Nguong_kinship": 0.0884,
    "So_cap_king_khac_tap": 0,
    "So_cap_king_khac_fold": 0,
    "Chi_so_danh_gia_chinh_de_xuat": "Macro F1",
    "Quy_tac": {
        "Su_dung_test_de_loc_SNP": False,
        "Su_dung_test_de_chon_AIM": False,
        "Su_dung_test_de_toi_uu_ML": False,
        "Fit_tien_xu_ly_tren_fold_training": True,
        "So_SNP_cuoi_cung": "Xac_dinh_bang_thuc_nghiem",
        "Nested_CV": "Chua_thiet_ke"
    },
    "SHA256_file_dau_vao": {
        d.relative_to(thu_muc_goc).as_posix(): ma_bam
        for d, ma_bam in cac_file_kiem_tra.items()
    },
    "SHA256_danh_sach_CV": {
        ten: hashlib.sha256(data).hexdigest()
        for ten, data in noi_dung.items()
    }
}

noi_dung["khoa_thiet_ke_thuc_nghiem.json"] = json.dumps(
    thiet_ke, indent=4, ensure_ascii=False
).encode("utf-8")

# 9. Bảo vệ file chính thức
for ten, data in noi_dung.items():
    duong_dan = thu_muc_split / ten
    if duong_dan.exists() and duong_dan.read_bytes() != data:
        raise RuntimeError(f"File đã tồn tại nhưng khác nội dung: {ten}")

# 10. Lưu kết quả
print("\n=== LƯU THIẾT KẾ THỰC NGHIỆM ===")

for ten, data in noi_dung.items():
    duong_dan = thu_muc_split / ten
    duong_dan.parent.mkdir(parents=True, exist_ok=True)

    if not duong_dan.exists():
        duong_dan.write_bytes(data)

    assert duong_dan.read_bytes() == data
    print("Đã xác nhận:", ten)

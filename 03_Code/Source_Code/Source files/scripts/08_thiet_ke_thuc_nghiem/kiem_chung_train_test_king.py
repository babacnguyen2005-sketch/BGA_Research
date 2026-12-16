
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import re
import pandas as pd

# 1. Xác định thư mục gốc
def tim_thu_muc_goc():
    for thu_muc in Path(__file__).resolve().parents:
        if all((thu_muc / ten).is_dir()
               for ten in ["data", "configs", "scripts", "metadata"]):
            return thu_muc
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án.")

thu_muc_goc = tim_thu_muc_goc()
thu_muc_split = thu_muc_goc / "data/processed/splits"
thu_muc_king = thu_muc_goc / "data/processed/king"

file_metadata = (
    thu_muc_goc / "data/processed/metadata_3202_king_groups.csv"
)

# 2. Kiểm chứng SHA-256
def tinh_sha256(duong_dan):
    return hashlib.sha256(duong_dan.read_bytes()).hexdigest()

with (thu_muc_split / "cau_hinh_split.json").open(
    encoding="utf-8"
) as file:
    cau_hinh = json.load(file)

print("=== KIỂM CHỨNG SHA-256 ===")

cac_file_kiem_tra = {
    file_metadata: cau_hinh["SHA256_metadata"],
    thu_muc_split / "chia_du_lieu_du_kien.csv":
        cau_hinh["SHA256_split_du_kien"],
    thu_muc_split / "thu_nghiem_100_phuong_an_split.csv":
        cau_hinh["SHA256_xep_hang"]
}

for ten_file, ma_bam in cau_hinh["SHA256_file_dau_ra"].items():
    cac_file_kiem_tra[thu_muc_split / ten_file] = ma_bam

for duong_dan, ma_bam in cac_file_kiem_tra.items():
    assert tinh_sha256(duong_dan) == ma_bam, duong_dan
    print(duong_dan.name, ": KHỚP")

# 3. Đọc metadata và Train/Test chính thức
metadata = pd.read_csv(
    file_metadata, dtype=str, keep_default_na=False
)

phan_chia = pd.read_csv(
    thu_muc_split / "chia_train_test.csv",
    dtype=str, keep_default_na=False
)

cac_cot = [
    "SampleID", "Population",
    "Superpopulation", "FamilyGroupFinal"
]

assert len(metadata) == 3202
assert len(phan_chia) == 3202
assert metadata["SampleID"].nunique() == 3202
assert phan_chia["SampleID"].nunique() == 3202

pd.testing.assert_frame_equal(
    metadata[cac_cot].sort_values("SampleID").reset_index(drop=True),
    phan_chia[cac_cot].sort_values("SampleID").reset_index(drop=True)
)

assert set(phan_chia["Tap"]) == {"Train", "Test"}

train = phan_chia[phan_chia["Tap"] == "Train"]
test = phan_chia[phan_chia["Tap"] == "Test"]

tap_train = set(train["SampleID"])
tap_test = set(test["SampleID"])
nhom_train = set(train["FamilyGroupFinal"])
nhom_test = set(test["FamilyGroupFinal"])

assert len(train) == 2561
assert len(test) == 641
assert len(nhom_train) == 1480
assert len(nhom_test) == 369
assert not (tap_train & tap_test)
assert not (nhom_train & nhom_test)
assert len(nhom_train | nhom_test) == 1849
assert tap_train | tap_test == set(metadata["SampleID"])

assert train["Population"].nunique() == 26
assert test["Population"].nunique() == 26
assert train["Superpopulation"].nunique() == 5
assert test["Superpopulation"].nunique() == 5

print("\n=== KIỂM CHỨNG TRAIN/TEST ===")
print("Train:", len(train))
print("Test:", len(test))
print("SampleID trùng:", len(tap_train & tap_test))
print("Nhóm gia đình trùng:", len(nhom_train & nhom_test))

# 4. Đối chiếu hai danh sách SampleID TXT
def doc_danh_sach_mau(ten_file):
    danh_sach = (
        (thu_muc_split / ten_file)
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert all(danh_sach)
    assert len(danh_sach) == len(set(danh_sach))
    return set(danh_sach)

assert doc_danh_sach_mau("train_samples.txt") == tap_train
assert doc_danh_sach_mau("test_samples.txt") == tap_test

print("train_samples.txt: KHỚP")
print("test_samples.txt: KHỚP")

# 5. Kiểm tra từng nhóm gia đình
so_tap_moi_nhom = (
    phan_chia.groupby("FamilyGroupFinal")["Tap"].nunique()
)

nhom_bi_chia = so_tap_moi_nhom[so_tap_moi_nhom > 1]

assert len(nhom_bi_chia) == 0

print("Nhóm gia đình bị chia tách:", len(nhom_bi_chia))

# Ánh xạ SampleID sang tập dữ liệu và nhóm gia đình
mau_sang_tap = dict(zip(
    phan_chia["SampleID"], phan_chia["Tap"]
))

mau_sang_nhom = dict(zip(
    phan_chia["SampleID"], phan_chia["FamilyGroupFinal"]
))

# 6. Đọc danh sách các cặp KING gần
king = pd.read_csv(
    thu_muc_king / "cac_cap_king_gan.csv",
    dtype=str, keep_default_na=False
)

assert len(king) == 1270

print("\n=== DỮ LIỆU KING ===")
print("Các cột:", list(king.columns))
print("Số cặp KING gần:", len(king))

# Chuẩn hóa tên cột để hỗ trợ IID1, #IID1, SampleID1...
cot_chuan = {
    re.sub(r"[^a-zA-Z0-9]", "", cot).upper(): cot
    for cot in king.columns
}

def tim_cot(cac_ten):
    for ten in cac_ten:
        if ten in cot_chuan:
            return cot_chuan[ten]
    raise ValueError(
        f"Không tìm thấy cột {cac_ten}. "
        f"Các cột hiện có: {list(king.columns)}"
    )

cot_mau1 = tim_cot(["IID1", "SAMPLEID1", "ID1", "SAMPLE1"])
cot_mau2 = tim_cot(["IID2", "SAMPLEID2", "ID2", "SAMPLE2"])
cot_kinship = tim_cot(["KINSHIP", "KINGKINSHIP"])

# 7. Kiểm chứng từng cặp KING
thong_ke = Counter()
thong_ke_bac = Counter()
cac_cap_da_doc = set()
cac_cap_khac_tap = []
so_cap_khac_nhom = 0

for _, dong in king.iterrows():
    mau1 = dong[cot_mau1]
    mau2 = dong[cot_mau2]
    kinship = float(dong[cot_kinship])

    assert mau1 in mau_sang_tap, mau1
    assert mau2 in mau_sang_tap, mau2
    assert mau1 != mau2
    assert math.isfinite(kinship)
    assert 0.0884 <= kinship < 0.354

    cap = tuple(sorted([mau1, mau2]))

    assert cap not in cac_cap_da_doc, cap
    cac_cap_da_doc.add(cap)

    if kinship >= 0.177:
        bac = "Bac_1"
    else:
        bac = "Bac_2"

    thong_ke_bac[bac] += 1

    tap1 = mau_sang_tap[mau1]
    tap2 = mau_sang_tap[mau2]

    if mau_sang_nhom[mau1] != mau_sang_nhom[mau2]:
        so_cap_khac_nhom += 1

    if tap1 == tap2:
        thong_ke[(bac, tap1)] += 1
    else:
        thong_ke[(bac, "Khac_tap")] += 1

        cac_cap_khac_tap.append({
            "SampleID1": mau1,
            "SampleID2": mau2,
            "Kinship": kinship,
            "Tap1": tap1,
            "Tap2": tap2
        })

assert len(cac_cap_da_doc) == 1270
assert thong_ke_bac["Bac_1"] == 1232
assert thong_ke_bac["Bac_2"] == 38
assert sum(thong_ke.values()) == 1270

# 8. Tổng hợp kết quả KING
print("\n=== PHÂN BỐ CÁC CẶP KING ===")
print(f"{'Quan he':<15}{'Train':>10}{'Test':>10}{'Khac tap':>12}")

for bac in ["Bac_1", "Bac_2"]:
    print(
        f"{bac:<15}"
        f"{thong_ke[(bac, 'Train')]:>10}"
        f"{thong_ke[(bac, 'Test')]:>10}"
        f"{thong_ke[(bac, 'Khac_tap')]:>12}"
    )

so_cap_train = sum(
    thong_ke[(bac, "Train")] for bac in ["Bac_1", "Bac_2"]
)

so_cap_test = sum(
    thong_ke[(bac, "Test")] for bac in ["Bac_1", "Bac_2"]
)

print("\nTổng cặp trong Train:", so_cap_train)
print("Tổng cặp trong Test:", so_cap_test)
print("Cặp KING khác FamilyGroupFinal:", so_cap_khac_nhom)
print("Cặp KING khác tập:", len(cac_cap_khac_tap))

for cap in cac_cap_khac_tap:
    print("Cặp vi phạm:", cap)

assert so_cap_khac_nhom == 0
assert len(cac_cap_khac_tap) == 0

# 9. Lưu báo cáo kiểm chứng
bao_cao = {
    "Trang_thai": "DAT",
    "SHA256_khop": True,
    "So_ca_the": len(phan_chia),
    "So_train": len(train),
    "So_test": len(test),
    "So_nhom_train": len(nhom_train),
    "So_nhom_test": len(nhom_test),
    "SampleID_trung": len(tap_train & tap_test),
    "Nhom_bi_chia": len(nhom_bi_chia),
    "Nguong_kinship": 0.0884,
    "So_cap_king_da_kiem_tra": len(king),
    "So_cap_bac_1": thong_ke_bac["Bac_1"],
    "So_cap_bac_2": thong_ke_bac["Bac_2"],
    "So_cap_trong_train": so_cap_train,
    "So_cap_trong_test": so_cap_test,
    "So_cap_king_khac_nhom": so_cap_khac_nhom,
    "So_cap_king_khac_tap": len(cac_cap_khac_tap),
    "Chi_tiet_king": [
        {
            "Bac_quan_he": bac,
            "Train": thong_ke[(bac, "Train")],
            "Test": thong_ke[(bac, "Test")],
            "Khac_tap": thong_ke[(bac, "Khac_tap")]
        }
        for bac in ["Bac_1", "Bac_2"]
    ],
    "SHA256_file_king": tinh_sha256(
        thu_muc_king / "cac_cap_king_gan.csv"
    )
}

file_dau_ra = thu_muc_split / "bao_cao_kiem_chung_train_test.json"

with file_dau_ra.open("w", encoding="utf-8") as file:
    json.dump(bao_cao, file, indent=4, ensure_ascii=False)

print("\n=== KẾT LUẬN ===")
print("KIỂM CHỨNG TRAIN/TEST VÀ KING: ĐẠT")
print("File báo cáo:", file_dau_ra)
print("Không thay đổi Train/Test chính thức.")
print("Chưa tạo Cross-validation folds.")

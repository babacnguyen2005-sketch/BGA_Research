"""- Mục tiêu
Bao nhiêu cặp bố – con và mẹ – con được ghi nhận trong metadata?
Bao nhiêu cặp trong số đó được KING nhận diện là họ hàng bậc 1?
Trong 1.270 cặp có Kinship ≥ 0,0884, bao nhiêu cặp thuộc cùng Family Group?
Bao nhiêu cặp thuộc hai Family Group khác nhau và cần bổ sung liên kết?
Có liên kết họ hàng gần nào giữa các Population khác nhau không?
"""

from pathlib import Path
from collections import defaultdict, Counter
import csv

# ==========================================
# 1. Khai báo đường dẫn
# ==========================================

def tim_thu_muc_goc():

    for thu_muc in Path(__file__).resolve().parents:

        if all(
            (thu_muc / ten).is_dir()
            for ten in [
                "data", "configs", "scripts", "metadata"
            ]
        ):
            return thu_muc

    raise FileNotFoundError(
        "Khong tim thay thu muc goc du an."
    )

thu_muc_goc = tim_thu_muc_goc()

thu_muc_xu_ly = thu_muc_goc / "data/processed"
thu_muc_king = thu_muc_xu_ly / "king"

nguong_king = 0.0884


# ==========================================
# 2. Hàm hỗ trợ
# ==========================================

def doc_csv(duong_dan):

    with duong_dan.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def chuan_hoa_cap(a, b):

    return tuple(sorted([a, b]))


def phan_loai_king(kinship):

    if kinship >= 0.354:
        return "Mau_trung_sinh_doi"

    elif kinship >= 0.177:
        return "Bac_1"

    elif kinship >= 0.0884:
        return "Bac_2"

    elif kinship >= 0.0442:
        return "Bac_3"

    else:
        return "Quan_he_xa_hon"


# ==========================================
# 3. Đọc metadata
# ==========================================

metadata = doc_csv(
    thu_muc_xu_ly / "metadata_comparison_3202.csv"
)

metadata_nhom = doc_csv(
    thu_muc_xu_ly / "metadata_3202_pedigree_groups.csv"
)

thong_tin_mau = {}
for dong in metadata_nhom:
    ma_mau = dong["SampleID"]
    thong_tin_mau[ma_mau] = dong
danh_sach_mau = set(thong_tin_mau)

assert len(metadata) == 3202
assert len(metadata_nhom) == 3202
assert len(danh_sach_mau) == 3202

assert {
    dong["SampleID"] for dong in metadata
} == danh_sach_mau

danh_sach_nhom = set()
for dong in metadata_nhom:
    danh_sach_nhom.add(dong["FamilyGroup"])

assert len(danh_sach_nhom) == 1869

print("=== DỮ LIỆU METADATA ===")

print("Số mẫu:", len(danh_sach_mau))
print("Family Group ban đầu:", len(danh_sach_nhom))


# ==========================================
# 4. Xây dựng danh sách cặp bố mẹ - con
# ==========================================

cap_pedigree = defaultdict(set)

lien_ket_ngoai = set()

cac_cot = [
    ("FatherID_ped", "Bo", "ped"),
    ("MotherID_ped", "Me", "ped"),
    ("FatherID_pop", "Bo", "pop"),
    ("MotherID_pop", "Me", "pop")
]

for dong in metadata:

    ma_con = dong["SampleID"]

    for cot, vai_tro, nguon in cac_cot:

        ma_bo_me = dong[cot].strip()

        # Bỏ qua thông tin bố mẹ bị thiếu
        if ma_bo_me in ["0", "", ".", "NA", "N/A", "-9"]:
            continue

        if ma_bo_me == ma_con:
            raise ValueError(
                f"ID bố mẹ trùng ID con: {ma_con}"
            )

        # Ghi nhận nếu bố mẹ nằm ngoài bộ genotype
        if ma_bo_me not in danh_sach_mau:

            lien_ket_ngoai.add(
                (ma_con, ma_bo_me, vai_tro, nguon)
            )

            continue

        cap = chuan_hoa_cap(ma_con, ma_bo_me)

        # Lưu thông tin nguồn và chiều quan hệ
        cap_pedigree[cap].add(
            (nguon, vai_tro, ma_bo_me, ma_con)
        )

print("\n=== QUAN HỆ PEDIGREE ===")

print("Số cặp bố mẹ - con duy nhất:", len(cap_pedigree))

print(
    "Số bản ghi liên kết bố mẹ ngoài bộ mẫu:",
    len(lien_ket_ngoai)
)

# Kiểm tra các liên kết đã thuộc cùng Family Group
for a, b in cap_pedigree:

    assert (
        thong_tin_mau[a]["FamilyGroup"]
        == thong_tin_mau[b]["FamilyGroup"]
    ), f"Pedigree khác nhóm: {a}, {b}"


# ==========================================
# 5. Khởi tạo kết quả đối chiếu
# ==========================================

ket_qua_pedigree = []

ket_qua_king_gan = []

ket_qua_khac_nhom = []

thong_ke_pedigree = Counter()

tong_cap = 0


# ==========================================
# 6. Đọc toàn bộ bảng KING
# ==========================================

file_king = thu_muc_king / "ket_qua_king.kin0"

with file_king.open(encoding="utf-8") as file:

    tieu_de = file.readline().lstrip("#").split()

    assert tieu_de == [
        "IID1", "IID2", "NSNP", "IBS0", "KINSHIP"
    ]

    for dong in file:

        if not dong.strip():
            continue

        iid1, iid2, nsnp, ibs0, kinship = dong.split()

        nsnp = int(nsnp)
        ibs0 = float(ibs0)
        kinship = float(kinship)

        tong_cap += 1

        cap = chuan_hoa_cap(iid1, iid2)

        co_pedigree = cap in cap_pedigree

        dat_nguong = kinship >= nguong_king

        # Chỉ lưu cặp bố mẹ - con hoặc họ hàng gần
        if not co_pedigree and not dat_nguong:
            continue

        a, b = cap

        mau_a = thong_tin_mau[a]
        mau_b = thong_tin_mau[b]

        nhom_a = mau_a["FamilyGroup"]
        nhom_b = mau_b["FamilyGroup"]

        cung_nhom = nhom_a == nhom_b

        bac_ho_hang = phan_loai_king(kinship)

        # Lấy thông tin phả hệ theo từng nguồn
        cac_quan_he = cap_pedigree.get(cap, set())

        quan_he_ped = {
            (vai_tro, bo_me, con)
            for nguon, vai_tro, bo_me, con in cac_quan_he
            if nguon == "ped"
        }

        quan_he_pop = {
            (vai_tro, bo_me, con)
            for nguon, vai_tro, bo_me, con in cac_quan_he
            if nguon == "pop"
        }

        thong_nhat = bool(
            quan_he_ped & quan_he_pop
        )

        mo_ta_ped = "; ".join(
            f"{vai_tro}: {bo_me} -> {con}"
            for vai_tro, bo_me, con in sorted(quan_he_ped)
        )

        mo_ta_pop = "; ".join(
            f"{vai_tro}: {bo_me} -> {con}"
            for vai_tro, bo_me, con in sorted(quan_he_pop)
        )

        # Tạo một bản ghi kết quả
        ban_ghi = {

            "IID1": a,
            "IID2": b,

            "Population1": mau_a["Population"],
            "Population2": mau_b["Population"],

            "Superpopulation1": mau_a["Superpopulation"],
            "Superpopulation2": mau_b["Superpopulation"],

            "FamilyGroup1": nhom_a,
            "FamilyGroup2": nhom_b,

            "NSNP": nsnp,
            "IBS0": ibs0,
            "KINSHIP": kinship,

            "Bac_ho_hang": bac_ho_hang,

            "Quan_he_ped": mo_ta_ped,
            "Quan_he_pop": mo_ta_pop,

            "Hai_nguon_cung_ghi_nhan": thong_nhat,

            "Co_pedigree_truc_tiep": co_pedigree,
            "Cung_FamilyGroup": cung_nhom,

            "Cung_Population": (
                mau_a["Population"] == mau_b["Population"]
            ),

            "Cung_Superpopulation": (
                mau_a["Superpopulation"]
                == mau_b["Superpopulation"]
            ),

            "Dat_nguong_KING": dat_nguong
        }

        # Nhóm 1: Các cặp bố mẹ - con
        if co_pedigree:

            ket_qua_pedigree.append(ban_ghi)

            thong_ke_pedigree[bac_ho_hang] += 1

        # Nhóm 2: Các cặp KING >= 0.0884
        if dat_nguong:

            ket_qua_king_gan.append(ban_ghi)

            # Nhóm 3: KING kết nối hai Family Group
            if not cung_nhom:

                ket_qua_khac_nhom.append(ban_ghi)


# ==========================================
# 7. Kiểm chứng kết quả
# ==========================================

assert tong_cap == 5124801

assert len(ket_qua_pedigree) == len(cap_pedigree)

assert len(ket_qua_king_gan) == 1270

assert sum(thong_ke_pedigree.values()) == len(cap_pedigree)

print("\n=== KIỂM CHỨNG ===")

print("Tổng cặp KING đã đọc:", tong_cap)

print("Số cặp pedigree đã đối chiếu:", len(ket_qua_pedigree))

print("KIỂM TRA: ĐẠT")


# ==========================================
# 8. Thống kê quan hệ bố mẹ - con
# ==========================================

tong_pedigree = len(ket_qua_pedigree)

so_bac_1 = thong_ke_pedigree["Bac_1"]

so_khong_bac_1 = tong_pedigree - so_bac_1

so_thong_nhat = sum(
    dong["Hai_nguon_cung_ghi_nhan"]
    for dong in ket_qua_pedigree
)

print("\n=== ĐỐI CHIẾU BỐ MẸ - CON ===")

print("Tổng cặp pedigree:", tong_pedigree)

print("Cặp được cả hai nguồn cùng ghi nhận:", so_thong_nhat)

print("KING xác định bậc 1:", so_bac_1)

print("KING không xác định bậc 1:", so_khong_bac_1)

print(
    "Tỷ lệ phù hợp bậc 1:",
    round(so_bac_1 / tong_pedigree * 100, 4),
    "%"
)

print(
    "Kinship nhỏ nhất:",
    min(dong["KINSHIP"] for dong in ket_qua_pedigree)
)

print(
    "Kinship lớn nhất:",
    max(dong["KINSHIP"] for dong in ket_qua_pedigree)
)

print(
    "IBS0 lớn nhất:",
    max(dong["IBS0"] for dong in ket_qua_pedigree)
)

for ten, so_luong in thong_ke_pedigree.items():

    print(f"{ten}: {so_luong}")


# ==========================================
# 9. Thống kê các liên kết KING gần
# ==========================================

tong_king_gan = len(ket_qua_king_gan)

so_khac_nhom = len(ket_qua_khac_nhom)

so_cung_nhom = tong_king_gan - so_khac_nhom

so_co_pedigree = sum(
    dong["Co_pedigree_truc_tiep"]
    for dong in ket_qua_king_gan
)

so_khac_pop = sum(
    not dong["Cung_Population"]
    for dong in ket_qua_king_gan
)

so_khac_super = sum(
    not dong["Cung_Superpopulation"]
    for dong in ket_qua_king_gan
)

print("\n=== PHÂN TÍCH KING >= 0.0884 ===")

print("Tổng cặp KING gần:", tong_king_gan)

print("Cặp có pedigree trực tiếp:", so_co_pedigree)

print(
    "Cặp không có pedigree trực tiếp:",
    tong_king_gan - so_co_pedigree
)

print("Cặp cùng Family Group:", so_cung_nhom)

print("Cặp khác Family Group:", so_khac_nhom)

print("Cặp khác Population:", so_khac_pop)

print("Cặp khác Superpopulation:", so_khac_super)


# ==========================================
# 10. Lưu kết quả
# ==========================================

def luu_csv(ten_file, du_lieu):

    duong_dan = thu_muc_king / ten_file

    # Sử dụng cấu trúc cột chung
    danh_sach_cot = list(ket_qua_pedigree[0].keys())

    with duong_dan.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=danh_sach_cot
        )

        writer.writeheader()
        writer.writerows(du_lieu)

    print("Đã lưu:", duong_dan)


print("\n=== LƯU KẾT QUẢ ===")

luu_csv(
    "doi_chieu_king_pedigree.csv",
    ket_qua_pedigree
)

luu_csv(
    "cac_cap_king_gan.csv",
    ket_qua_king_gan
)

luu_csv(
    "lien_ket_king_khac_nhom.csv",
    ket_qua_khac_nhom
)

print("\nHOÀN THÀNH ĐỐI CHIẾU KING VÀ PEDIGREE.")

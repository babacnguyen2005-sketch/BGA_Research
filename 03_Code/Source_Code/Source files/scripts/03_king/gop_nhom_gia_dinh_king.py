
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
# 2. Hàm đọc và ghi CSV
# ==========================================

def doc_csv(duong_dan):

    with duong_dan.open(encoding="utf-8-sig") as file:

        return list(csv.DictReader(file))


def luu_csv(duong_dan, du_lieu):

    with duong_dan.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(du_lieu[0].keys())
        )

        writer.writeheader()
        writer.writerows(du_lieu)

    print("Đã lưu:", duong_dan)


# ==========================================
# 3. Đọc dữ liệu đầu vào
# ==========================================

metadata = doc_csv(
    thu_muc_xu_ly
    / "metadata_3202_pedigree_groups.csv"
)

lien_ket_king = doc_csv(
    thu_muc_king
    / "lien_ket_king_khac_nhom.csv"
)

cac_cap_king_gan = doc_csv(
    thu_muc_king
    / "cac_cap_king_gan.csv"
)

thong_tin_mau = {
    dong["SampleID"]: dong
    for dong in metadata
}

danh_sach_nhom = sorted({
    dong["FamilyGroup"]
    for dong in metadata
})

assert len(metadata) == 3202
assert len(thong_tin_mau) == 3202
assert len(danh_sach_nhom) == 1869

assert len(lien_ket_king) == 42
assert len(cac_cap_king_gan) == 1270

print("=== DỮ LIỆU BAN ĐẦU ===")

print("Số cá thể:", len(metadata))
print("Số Family Group:", len(danh_sach_nhom))
print("Số liên kết KING khác nhóm:", len(lien_ket_king))


# ==========================================
# 4. Khởi tạo Graph
# ==========================================

do_thi = {
    nhom: set()
    for nhom in danh_sach_nhom
}

cac_canh = set()


# ==========================================
# 5. Bổ sung liên kết KING
# ==========================================

for dong in lien_ket_king:

    iid1 = dong["IID1"]
    iid2 = dong["IID2"]

    nhom1 = thong_tin_mau[iid1]["FamilyGroup"]
    nhom2 = thong_tin_mau[iid2]["FamilyGroup"]

    kinship = float(dong["KINSHIP"])

    # Kiểm tra tính nhất quán của dữ liệu
    assert kinship >= nguong_king

    assert nhom1 == dong["FamilyGroup1"]
    assert nhom2 == dong["FamilyGroup2"]

    assert nhom1 != nhom2

    # Tạo Graph vô hướng
    do_thi[nhom1].add(nhom2)
    do_thi[nhom2].add(nhom1)

    # Lưu cạnh duy nhất giữa hai nhóm
    canh = tuple(sorted([nhom1, nhom2]))

    cac_canh.add(canh)


print("\n=== GRAPH ===")

print("Số đỉnh:", len(do_thi))
print("Số cạnh duy nhất:", len(cac_canh))


# ==========================================
# 6. Tìm Connected Components bằng DFS
# ==========================================

da_tham = set()

cac_thanh_phan = []

for nhom in danh_sach_nhom:

    if nhom in da_tham:
        continue

    ngan_xep = [nhom]

    thanh_phan = []

    da_tham.add(nhom)

    while ngan_xep:

        nhom_hien_tai = ngan_xep.pop()

        thanh_phan.append(nhom_hien_tai)

        for nhom_ke in sorted(do_thi[nhom_hien_tai]):

            if nhom_ke not in da_tham:

                da_tham.add(nhom_ke)

                ngan_xep.append(nhom_ke)

    cac_thanh_phan.append(sorted(thanh_phan))


assert da_tham == set(danh_sach_nhom)

assert sum(
    len(x) for x in cac_thanh_phan
) == len(danh_sach_nhom)


# ==========================================
# 7. Tạo mã Family Group cuối cùng
# ==========================================

anh_xa_nhom = {}

for thanh_phan in cac_thanh_phan:

    # Sử dụng mã nhóm nhỏ nhất làm đại diện
    nhom_dai_dien = min(thanh_phan)

    for nhom_cu in thanh_phan:

        anh_xa_nhom[nhom_cu] = nhom_dai_dien


# ==========================================
# 8. Gán Family Group cuối cùng cho mỗi mẫu
# ==========================================

metadata_cuoi = []

for dong in metadata:

    ban_ghi = dong.copy()

    nhom_cu = dong["FamilyGroup"]

    ban_ghi["FamilyGroupFinal"] = (
        anh_xa_nhom[nhom_cu]
    )

    metadata_cuoi.append(ban_ghi)


# ==========================================
# 9. Kiểm chứng kết quả
# ==========================================

assert len(metadata_cuoi) == 3202

assert len({
    dong["SampleID"] for dong in metadata_cuoi
}) == 3202

nhom_cuoi_theo_mau = {
    dong["SampleID"]: dong["FamilyGroupFinal"]
    for dong in metadata_cuoi
}

# Kiểm tra các nhóm pedigree không bị chia tách
kiem_tra_nhom_cu = defaultdict(set)

for dong in metadata_cuoi:

    kiem_tra_nhom_cu[dong["FamilyGroup"]].add(
        dong["FamilyGroupFinal"]
    )

assert all(
    len(x) == 1
    for x in kiem_tra_nhom_cu.values()
)

# Kiểm tra toàn bộ 1270 liên kết KING gần
for dong in cac_cap_king_gan:

    iid1 = dong["IID1"]
    iid2 = dong["IID2"]

    assert float(dong["KINSHIP"]) >= nguong_king

    assert (
        nhom_cuoi_theo_mau[iid1]
        == nhom_cuoi_theo_mau[iid2]
    ), f"Liên kết khác nhóm: {iid1}, {iid2}"

# Kiểm tra dữ liệu metadata gốc được bảo toàn
for dong_cu, dong_moi in zip(metadata, metadata_cuoi):

    assert all(
        dong_moi[cot] == gia_tri
        for cot, gia_tri in dong_cu.items()
    )


# ==========================================
# 10. Thống kê Family Group
# ==========================================

kich_thuoc_nhom = Counter(
    dong["FamilyGroupFinal"]
    for dong in metadata_cuoi
)

phan_bo_kich_thuoc = Counter(
    kich_thuoc_nhom.values()
)

so_nhom_cu = len(danh_sach_nhom)
so_nhom_moi = len(kich_thuoc_nhom)

assert so_nhom_moi == len(cac_thanh_phan)

assert sum(kich_thuoc_nhom.values()) == 3202

cac_nhom_duoc_gop = [
    x for x in cac_thanh_phan
    if len(x) > 1
]

print("\n=== KẾT QUẢ GỘP FAMILY GROUP ===")

print("Số cá thể:", len(metadata_cuoi))
print("Số nhóm ban đầu:", so_nhom_cu)
print("Số nhóm cuối cùng:", so_nhom_moi)
print("Số nhóm giảm:", so_nhom_cu - so_nhom_moi)

print(
    "Số nhóm hình thành từ việc gộp:",
    len(cac_nhom_duoc_gop)
)

print("Nhóm lớn nhất:", max(kich_thuoc_nhom.values()))

print(
    "Số nhóm chỉ có một cá thể:",
    phan_bo_kich_thuoc[1]
)

print(
    "Số nhóm có nhiều cá thể:",
    so_nhom_moi - phan_bo_kich_thuoc[1]
)

print("\n=== PHÂN BỐ KÍCH THƯỚC NHÓM ===")

for kich_thuoc, so_nhom in sorted(
    phan_bo_kich_thuoc.items()
):

    print(
        f"Kích thước {kich_thuoc}: "
        f"{so_nhom} nhóm"
    )


# ==========================================
# 11. Phân tích nhóm khác Population
# ==========================================

population_theo_nhom = defaultdict(set)

superpopulation_theo_nhom = defaultdict(set)

for dong in metadata_cuoi:

    nhom = dong["FamilyGroupFinal"]

    population_theo_nhom[nhom].add(
        dong["Population"]
    )

    superpopulation_theo_nhom[nhom].add(
        dong["Superpopulation"]
    )

nhom_da_population = {
    nhom: pop
    for nhom, pop in population_theo_nhom.items()
    if len(pop) > 1
}

nhom_da_superpopulation = {
    nhom: pop
    for nhom, pop in superpopulation_theo_nhom.items()
    if len(pop) > 1
}

print("\n=== KIỂM TRA NHÃN QUẦN THỂ ===")

print(
    "Số nhóm có nhiều Population:",
    len(nhom_da_population)
)

print(
    "Số nhóm có nhiều Superpopulation:",
    len(nhom_da_superpopulation)
)

for nhom, pop in sorted(nhom_da_population.items()):

    print(nhom, ":", ", ".join(sorted(pop)))


# ==========================================
# 12. Lưu metadata cuối cùng
# ==========================================

luu_csv(
    thu_muc_xu_ly / "metadata_3202_king_groups.csv",
    metadata_cuoi
)


# ==========================================
# 13. Lưu bảng ánh xạ Family Group
# ==========================================

bang_anh_xa = [

    {
        "FamilyGroup": nhom_cu,
        "FamilyGroupFinal": nhom_moi
    }

    for nhom_cu, nhom_moi in sorted(
        anh_xa_nhom.items()
    )
]

luu_csv(
    thu_muc_king / "anh_xa_family_group.csv",
    bang_anh_xa
)


# ==========================================
# 14. Lưu thống kê kích thước nhóm
# ==========================================

bang_kich_thuoc = [

    {
        "FamilyGroupFinal": nhom,
        "So_mau": so_mau,
        "Population": ";".join(
            sorted(population_theo_nhom[nhom])
        ),
        "Superpopulation": ";".join(
            sorted(superpopulation_theo_nhom[nhom])
        )
    }

    for nhom, so_mau in sorted(
        kich_thuoc_nhom.items()
    )
]

luu_csv(
    thu_muc_xu_ly / "family_group_king_sizes_3202.csv",
    bang_kich_thuoc
)

print("\n=== KIỂM CHỨNG CUỐI CÙNG ===")

print("Số mẫu bị loại: 0")
print("Số nhãn Population bị thay đổi: 0")
print("Số nhóm pedigree bị chia tách: 0")
print("Số cặp KING gần còn khác nhóm: 0")

print("KIỂM TRA: ĐẠT")

print("\nHOÀN THÀNH GỘP FAMILY GROUP.")

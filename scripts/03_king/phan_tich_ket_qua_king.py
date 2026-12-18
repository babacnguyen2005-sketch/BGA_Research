
from pathlib import Path
import math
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

thu_muc_king = thu_muc_goc / "data/processed/king"

file_king = thu_muc_king / "ket_qua_king.kin0"

file_psam = thu_muc_king / "du_lieu_king_toan_genome.psam"


# ==========================================
# 2. Đọc danh sách Sample ID chuẩn
# ==========================================

with file_psam.open(encoding="utf-8") as file:

    tieu_de = file.readline().lstrip("#").split()

    vi_tri_iid = tieu_de.index("IID")

    danh_sach_mau = [
        dong.split()[vi_tri_iid]
        for dong in file
        if dong.strip()
    ]

so_mau = len(danh_sach_mau)

assert so_mau == 3202
assert len(set(danh_sach_mau)) == so_mau

ma_mau = {
    ten_mau: i
    for i, ten_mau in enumerate(danh_sach_mau)
}

so_cap_ky_vong = so_mau * (so_mau - 1) // 2

# Đánh dấu những cặp đã xuất hiện
da_gap = bytearray(so_cap_ky_vong)


# ==========================================
# 3. Khởi tạo biến thống kê
# ==========================================

thong_ke = {
    "Mau_trung_sinh_doi": 0,
    "Ho_hang_bac_1": 0,
    "Ho_hang_bac_2": 0,
    "Ho_hang_bac_3": 0,
    "Quan_he_xa_hon": 0
}

tong_cap = 0

nsnp_min = 279763
nsnp_max = 0

kinship_min = float("inf")
kinship_max = float("-inf")


# ==========================================
# 4. Đọc toàn bộ kết quả KING
# ==========================================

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

        # Kiểm tra hai Sample ID
        assert iid1 in ma_mau
        assert iid2 in ma_mau
        assert iid1 != iid2

        # Kiểm tra giá trị số
        assert 0 < nsnp <= 279763
        assert math.isfinite(ibs0)
        assert math.isfinite(kinship)
        assert 0 <= ibs0 <= 1
        assert kinship <= 0.5

        # Chuẩn hóa thứ tự của cặp cá thể
        a, b = sorted([ma_mau[iid1], ma_mau[iid2]])

        # Tạo chỉ số duy nhất cho mỗi cặp
        vi_tri_cap = b * (b - 1) // 2 + a

        # Phát hiện cặp trùng lặp
        if da_gap[vi_tri_cap]:
            raise ValueError(
                f"Phát hiện cặp trùng: {iid1}, {iid2}"
            )

        da_gap[vi_tri_cap] = 1

        tong_cap += 1

        # Cập nhật giá trị nhỏ nhất, lớn nhất
        nsnp_min = min(nsnp_min, nsnp)
        nsnp_max = max(nsnp_max, nsnp)

        kinship_min = min(kinship_min, kinship)
        kinship_max = max(kinship_max, kinship)

        # Phân loại quan hệ họ hàng
        if kinship >= 0.354:

            thong_ke["Mau_trung_sinh_doi"] += 1

        elif kinship >= 0.177:

            thong_ke["Ho_hang_bac_1"] += 1

        elif kinship >= 0.0884:

            thong_ke["Ho_hang_bac_2"] += 1

        elif kinship >= 0.0442:

            thong_ke["Ho_hang_bac_3"] += 1

        else:

            thong_ke["Quan_he_xa_hon"] += 1


# ==========================================
# 5. Kiểm chứng tính đầy đủ
# ==========================================

assert tong_cap == so_cap_ky_vong
assert sum(da_gap) == so_cap_ky_vong
assert sum(thong_ke.values()) == tong_cap

print("=== KIỂM TRA KẾT QUẢ KING ===")

print("Số mẫu:", so_mau)
print("Số cặp kỳ vọng:", so_cap_ky_vong)
print("Số cặp thực tế:", tong_cap)
print("Cặp trùng lặp: 0")
print("Sample ID không hợp lệ: 0")

print("\n=== PHẠM VI GIÁ TRỊ ===")

print("NSNP nhỏ nhất:", nsnp_min)
print("NSNP lớn nhất:", nsnp_max)

print("Kinship nhỏ nhất:", kinship_min)
print("Kinship lớn nhất:", kinship_max)


# ==========================================
# 6. In thống kê quan hệ họ hàng
# ==========================================

print("\n=== PHÂN LOẠI QUAN HỆ HỌ HÀNG ===")

for ten_nhom, so_luong in thong_ke.items():

    ty_le = so_luong / tong_cap * 100

    print(
        f"{ten_nhom}: {so_luong} cặp "
        f"({ty_le:.6f}%)"
    )

so_cap_can_gop = (
    thong_ke["Mau_trung_sinh_doi"]
    + thong_ke["Ho_hang_bac_1"]
    + thong_ke["Ho_hang_bac_2"]
)

print("\nSố cặp Kinship >= 0.0884:", so_cap_can_gop)

print("\nKIỂM TRA: ĐẠT")


# ==========================================
# 7. Lưu kết quả thống kê
# ==========================================

file_thong_ke = thu_muc_king / "thong_ke_quan_he_king.csv"

with file_thong_ke.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Nhom_quan_he",
        "So_cap",
        "Ty_le_phan_tram"
    ])

    for ten_nhom, so_luong in thong_ke.items():

        writer.writerow([
            ten_nhom,
            so_luong,
            so_luong / tong_cap * 100
        ])

print("Đã lưu:", file_thong_ke)

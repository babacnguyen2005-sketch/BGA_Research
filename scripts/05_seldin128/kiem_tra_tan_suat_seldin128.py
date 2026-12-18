
from pathlib import Path
from collections import Counter
import xlrd
import math
import re

# 1. Xác định thư mục gốc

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
        "Không tìm thấy thư mục gốc dự án."
    )


thu_muc_goc = tim_thu_muc_goc()

file_nguon = (
    thu_muc_goc / "metadata"
    / "2041-2223-2-1-S2.XLS"
)

# 2. Đọc bảng Allele Frequency

workbook = xlrd.open_workbook(str(file_nguon))

sheet = workbook.sheet_by_name(
    "Frequency Table Supl 2"
)

assert sheet.nrows == 126
assert sheet.ncols == 130

assert sheet.cell_value(3, 0).strip() == "Site name"
assert sheet.cell_value(5, 0).strip() == "Alternate bases"

danh_sach_snp = [
    str(sheet.cell_value(3, cot)).strip().lower()
    for cot in range(2, sheet.ncols)
]

assert len(danh_sach_snp) == 128
assert len(set(danh_sach_snp)) == 128

assert all(
    re.fullmatch(r"rs[0-9]+", rsid)
    for rsid in danh_sach_snp
)

# 3. Kiểm tra các cặp allele

thong_ke_allele = Counter()

for cot in range(2, sheet.ncols):

    allele = str(
        sheet.cell_value(5, cot)
    ).strip().upper()

    assert re.fullmatch(r"[ACGT]/[ACGT]", allele)

    a, b = allele.split("/")

    assert a != b

    cap_allele = "/".join(sorted([a, b]))

    thong_ke_allele[cap_allele] += 1

print("=== PHÂN BỐ CẶP ALLELE ===")

for cap, so_luong in sorted(
    thong_ke_allele.items()
):
    print(cap, ":", so_luong)

so_palindromic = (
    thong_ke_allele["A/T"]
    + thong_ke_allele["C/G"]
)

print("Số Palindromic SNP:", so_palindromic)

# 4. Kiểm tra danh sách quần thể

danh_sach_quan_the = []
danh_sach_index = []

for hang in range(7, sheet.nrows):

    ten = str(
        sheet.cell_value(hang, 0)
    ).strip()

    chi_so = sheet.cell_value(hang, 1)

    danh_sach_quan_the.append(ten)
    danh_sach_index.append(chi_so)

print("\n=== DANH SÁCH QUẦN THỂ ===")

print("Số hàng quần thể:", len(danh_sach_quan_the))

print(
    "Số tên quần thể duy nhất:",
    len(set(danh_sach_quan_the))
)

print(
    "Số tên trống:",
    danh_sach_quan_the.count("")
)

print(
    "Số Index duy nhất:",
    len(set(danh_sach_index))
)

print(
    "Index đúng thứ tự 1-119:",
    danh_sach_index == list(range(1, 120))
)

# 5. Kiểm tra toàn bộ tần suất

thong_ke = Counter()

tan_suat_hop_le = []

cac_o_bat_thuong = []

thieu_theo_snp = Counter()

thieu_theo_quan_the = Counter()

for hang in range(7, sheet.nrows):

    quan_the = danh_sach_quan_the[hang - 7]

    for cot in range(2, sheet.ncols):

        rsid = danh_sach_snp[cot - 2]

        gia_tri = sheet.cell_value(hang, cot)

        thong_ke["Tong_so_o"] += 1

        # Kiểm tra dữ liệu thiếu

        if (
            isinstance(gia_tri, str)
            and gia_tri.strip().upper()
            in {"", "NA", "N/A", "-", ".", "NN"}
        ):

            thong_ke["Thieu"] += 1

            thieu_theo_snp[rsid] += 1

            thieu_theo_quan_the[quan_the] += 1

            continue

        # Kiểm tra kiểu dữ liệu

        if (
            sheet.cell_type(hang, cot)
            != xlrd.XL_CELL_NUMBER
        ):

            thong_ke["Khong_phai_so"] += 1

            cac_o_bat_thuong.append(
                (hang + 1, cot + 1,
                 quan_the, rsid, gia_tri)
            )

            continue

        # Kiểm tra miền giá trị

        if (
            not math.isfinite(gia_tri)
            or not 0 <= gia_tri <= 1
        ):

            thong_ke["Ngoai_pham_vi"] += 1

            cac_o_bat_thuong.append(
                (hang + 1, cot + 1,
                 quan_the, rsid, gia_tri)
            )

            continue

        thong_ke["Hop_le"] += 1

        tan_suat_hop_le.append(gia_tri)

        if gia_tri == 0:
            thong_ke["Bang_0"] += 1

        elif gia_tri == 1:
            thong_ke["Bang_1"] += 1

        else:
            thong_ke["Nam_giua_0_va_1"] += 1

# 6. Thống kê kết quả

print("\n=== KIỂM TRA TẦN SUẤT ALLELE ===")

for ten in [
    "Tong_so_o",
    "Hop_le",
    "Thieu",
    "Khong_phai_so",
    "Ngoai_pham_vi",
    "Bang_0",
    "Bang_1",
    "Nam_giua_0_va_1"
]:
    print(ten, ":", thong_ke[ten])

assert thong_ke["Tong_so_o"] == 119 * 128

assert thong_ke["Tong_so_o"] == sum(
    thong_ke[ten]
    for ten in [
        "Hop_le",
        "Thieu",
        "Khong_phai_so",
        "Ngoai_pham_vi"
    ]
)

print(
    "\nTỷ lệ ô hợp lệ:",
    f"{100 * thong_ke['Hop_le'] / thong_ke['Tong_so_o']:.4f}%"
)

if tan_suat_hop_le:

    print("Tần suất nhỏ nhất:", min(tan_suat_hop_le))

    print("Tần suất lớn nhất:", max(tan_suat_hop_le))

# 7. Kiểm tra dữ liệu thiếu

print("\n=== DỮ LIỆU THIẾU ===")

print("Số SNP có tần suất thiếu:", len(thieu_theo_snp))

print(
    "Số quần thể có tần suất thiếu:",
    len(thieu_theo_quan_the)
)

for rsid, so_luong in thieu_theo_snp.most_common(10):

    print(rsid, ":", so_luong)

for quan_the, so_luong in (
    thieu_theo_quan_the.most_common(10)
):

    print(quan_the, ":", so_luong)

# 8. Kiểm tra bất thường

print("\n=== CÁC Ô BẤT THƯỜNG ===")

for ban_ghi in cac_o_bat_thuong[:20]:

    print(ban_ghi)

print(
    "Tổng số ô bất thường:",
    len(cac_o_bat_thuong)
)

workbook.release_resources()

if cac_o_bat_thuong:

    print("\nKIỂM TRA: CẦN XEM XÉT THÊM")

elif thong_ke["Thieu"]:

    print("\nKIỂM TRA: CÓ DỮ LIỆU THIẾU")

else:

    print("\nKIỂM TRA GIÁ TRỊ TẦN SUẤT: ĐẠT")

print("Chưa xác định allele được đếm trong S2.")

print("Không thay đổi dữ liệu nguồn.")


from pathlib import Path
from collections import Counter
import xlrd
import csv
import re
import math

# ==========================================
# 1. Xác định thư mục gốc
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
        "Không tìm thấy thư mục gốc dự án."
    )


thu_muc_goc = tim_thu_muc_goc()

thu_muc_metadata = thu_muc_goc / "metadata"

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Hàm nhận diện rsID
# ==========================================

def la_rsid(gia_tri):

    return bool(
        re.fullmatch(
            r"rs[0-9]+",
            str(gia_tri).strip(),
            flags=re.IGNORECASE
        )
    )


# ==========================================
# 3. Đọc danh sách SNP từ S2
# ==========================================

workbook_s2 = xlrd.open_workbook(
    str(
        thu_muc_metadata
        / "2041-2223-2-1-S2.XLS"
    )
)

sheet_s2 = workbook_s2.sheet_by_name(
    "Frequency Table Supl 2"
)

assert sheet_s2.cell_value(3, 0).strip() == "Site name"

assert (
    sheet_s2.cell_value(5, 0).strip()
    == "Alternate bases"
)

danh_sach_s2 = []

allele_s2 = {}

print("=== KIỂM TRA FILE S2 ===")

for cot in range(2, sheet_s2.ncols):

    rsid = str(
        sheet_s2.cell_value(3, cot)
    ).strip().lower()

    allele = str(
        sheet_s2.cell_value(5, cot)
    ).strip().upper()

    assert la_rsid(rsid), (
        f"rsID không hợp lệ tại cột {cot + 1}: {rsid}"
    )

    assert re.fullmatch(
        r"[ACGT]/[ACGT]", allele
    ), f"Allele không hợp lệ: {rsid} {allele}"

    a, b = allele.split("/")

    assert a != b

    assert rsid not in allele_s2, (
        f"rsID trùng lặp: {rsid}"
    )

    danh_sach_s2.append(rsid)

    allele_s2[rsid] = (a, b)

print("Tổng số SNP:", len(danh_sach_s2))

print("Số rsID duy nhất:", len(set(danh_sach_s2)))

assert len(danh_sach_s2) == 128

workbook_s2.release_resources()


# ==========================================
# 4. Xác định cột rsID trong S3
# ==========================================

workbook_s3 = xlrd.open_workbook(
    str(
        thu_muc_metadata
        / "2041-2223-2-1-S3.XLS"
    )
)

sheet_s3 = workbook_s3.sheet_by_name(
    "Suppl Table 3"
)

rsid_theo_cot = {}

print("\n=== KIỂM TRA CẤU TRÚC FILE S3 ===")

for cot in range(sheet_s3.ncols):

    cac_rsid = []

    for hang in range(sheet_s3.nrows):

        gia_tri = sheet_s3.cell_value(hang, cot)

        if la_rsid(gia_tri):

            cac_rsid.append(
                (hang, str(gia_tri).strip().lower())
            )

    rsid_theo_cot[cot] = cac_rsid

    print(
        f"Cột {cot + 1}:",
        len(cac_rsid),
        "rsID"
    )

# Tìm cột chứa đúng 128 rsID

cac_cot_ung_vien = [

    cot

    for cot, du_lieu in rsid_theo_cot.items()

    if len(du_lieu) == 128

    and len({
        rsid for _, rsid in du_lieu
    }) == 128
]

print(
    "Các cột ứng viên:",
    [cot + 1 for cot in cac_cot_ung_vien]
)

assert len(cac_cot_ung_vien) == 1, (
    "Chưa xác định được duy nhất cột 128 AISNP."
)

cot_aisnp = cac_cot_ung_vien[0]

# Theo mô tả của tác giả,
# AISNP nằm ở cột rsID phía bên phải

cot_rsid_cuoi = max(
    cot for cot, du_lieu in rsid_theo_cot.items()
    if du_lieu
)

assert cot_aisnp == cot_rsid_cuoi

print("Cột AISNP được xác định:", cot_aisnp + 1)

print("\nCác hàng đầu của vùng dữ liệu AISNP:")

for hang, rsid in rsid_theo_cot[cot_aisnp][:5]:

    print(
        f"Hàng {hang + 1}:",
        sheet_s3.row_values(hang)
    )


# ==========================================
# 5. Đọc rsID và FST từ S3
# ==========================================

danh_sach_s3 = []

fst_s3 = {}

cot_fst = cot_aisnp + 1

assert cot_fst < sheet_s3.ncols

for hang, rsid in rsid_theo_cot[cot_aisnp]:

    gia_tri_fst = sheet_s3.cell_value(
        hang, cot_fst
    )

    assert isinstance(gia_tri_fst, (int, float)), (
        f"FST không phải số: {rsid} {gia_tri_fst}"
    )

    assert math.isfinite(gia_tri_fst)

    danh_sach_s3.append(rsid)

    fst_s3[rsid] = gia_tri_fst

print("\n=== THỐNG KÊ FILE S3 ===")

print("Tổng SNP AISNP:", len(danh_sach_s3))

print("Số giá trị FST:", len(fst_s3))

print("FST nhỏ nhất:", min(fst_s3.values()))

print("FST lớn nhất:", max(fst_s3.values()))

print(
    "FST trung bình:",
    sum(fst_s3.values()) / len(fst_s3)
)

print(
    "Số FST nằm ngoài [0, 1]:",
    sum(
        not 0 <= x <= 1
        for x in fst_s3.values()
    )
)

workbook_s3.release_resources()


# ==========================================
# 6. Đối chiếu rsID giữa S2 và S3
# ==========================================

tap_s2 = set(danh_sach_s2)

tap_s3 = set(danh_sach_s3)

print("\n=== ĐỐI CHIẾU S2 VÀ S3 ===")

print("Số SNP trong S2:", len(tap_s2))

print("Số SNP trong S3:", len(tap_s3))

print("Số SNP chung:", len(tap_s2 & tap_s3))

print("Chỉ có trong S2:", sorted(tap_s2 - tap_s3))

print("Chỉ có trong S3:", sorted(tap_s3 - tap_s2))

print("Hai danh sách giống nhau:", tap_s2 == tap_s3)

assert len(tap_s2) == 128

assert len(tap_s3) == 128

assert tap_s2 == tap_s3


# ==========================================
# 7. Đối chiếu manifest cũ
# ==========================================

file_manifest_cu = (
    thu_muc_panel / "seldin_128_manifest.csv"
)

with file_manifest_cu.open(
    encoding="utf-8-sig"
) as file:

    manifest_cu = list(csv.DictReader(file))

tap_manifest_cu = {

    dong["rsid"].strip().lower()

    for dong in manifest_cu
}

print("\n=== ĐỐI CHIẾU MANIFEST CŨ ===")

print("Số bản ghi manifest:", len(manifest_cu))

print("Số rsID duy nhất:", len(tap_manifest_cu))

print(
    "Số SNP chung với S2:",
    len(tap_manifest_cu & tap_s2)
)

print(
    "SNP nguồn thiếu trong manifest:",
    sorted(tap_s2 - tap_manifest_cu)
)

print(
    "SNP thừa trong manifest:",
    sorted(tap_manifest_cu - tap_s2)
)

manifest_khop = (
    len(manifest_cu) == 128
    and tap_manifest_cu == tap_s2
)

print("Manifest cũ khớp nguồn:", manifest_khop)


# ==========================================
# 8. Kiểm tra sơ bộ allele của manifest cũ
# ==========================================

thong_ke_allele = Counter()

cac_allele_khac = []

for dong in manifest_cu:

    rsid = dong["rsid"].strip().lower()

    if rsid not in allele_s2:

        thong_ke_allele["Khong_co_trong_nguon"] += 1

        continue

    allele_cu = (

        dong["allele1"].strip().upper(),

        dong["allele2"].strip().upper()
    )

    allele_nguon = allele_s2[rsid]

    if allele_cu == allele_nguon:

        thong_ke_allele["Khop_ca_thu_tu"] += 1

    elif set(allele_cu) == set(allele_nguon):

        thong_ke_allele["Khop_nhung_dao_thu_tu"] += 1

    else:

        thong_ke_allele["Khong_khop"] += 1

        cac_allele_khac.append(
            (rsid, allele_nguon, allele_cu)
        )

print("\n=== ĐỐI CHIẾU ALLELE SƠ BỘ ===")

for ten, so_luong in sorted(
    thong_ke_allele.items()
):

    print(f"{ten}: {so_luong}")

for ban_ghi in cac_allele_khac:

    print("Allele khác biệt:", ban_ghi)


# ==========================================
# 9. Hiển thị danh sách SNP
# ==========================================

print("\n=== DANH SÁCH SELDIN-128 ===")

for stt, rsid in enumerate(
    danh_sach_s2, start=1
):

    a, b = allele_s2[rsid]

    print(
        stt,
        rsid,
        f"{a}/{b}",
        "FST:",
        fst_s3[rsid]
    )

print("\nKIỂM TRA DANH SÁCH S2 VÀ S3: ĐẠT")

if manifest_khop:

    print("MANIFEST CŨ: KHỚP DANH SÁCH RSID")

else:

    print("MANIFEST CŨ: CẦN KIỂM TRA THÊM")

print("Chưa kiểm chứng mapping GRCh38.")

print("Chưa thay đổi hoặc tạo file dữ liệu.")

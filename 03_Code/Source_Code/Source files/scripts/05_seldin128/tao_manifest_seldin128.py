
from pathlib import Path
from collections import Counter, defaultdict
import csv
import re
import xlrd


# ==========================================
# 1. Xác định thư mục gốc và hàm đọc CSV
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


def doc_csv(duong_dan):

    with duong_dan.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


thu_muc_goc = tim_thu_muc_goc()

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Đọc danh sách SNP từ file nguồn S2
# ==========================================

workbook = xlrd.open_workbook(
    str(
        thu_muc_goc
        / "metadata/2041-2223-2-1-S2.XLS"
    )
)

sheet = workbook.sheet_by_name(
    "Frequency Table Supl 2"
)

assert sheet.ncols == 130

assert sheet.cell_value(3, 0).strip() == "Site name"

assert (
    sheet.cell_value(5, 0).strip()
    == "Alternate bases"
)

nguon = {}

for cot in range(2, sheet.ncols):

    rsid = str(
        sheet.cell_value(3, cot)
    ).strip().lower()

    allele = str(
        sheet.cell_value(5, cot)
    ).strip().upper()

    assert re.fullmatch(r"rs[0-9]+", rsid)

    assert re.fullmatch(
        r"[ACGT]/[ACGT]", allele
    )

    a, b = allele.split("/")

    assert a != b

    assert rsid not in nguon

    nguon[rsid] = (a, b)

workbook.release_resources()

assert len(nguon) == 128


# ==========================================
# 3. Đọc kết quả kiểm chứng VCF
# ==========================================

chi_tiet = doc_csv(
    thu_muc_panel
    / "kiem_tra_vcf_seldin128_chi_tiet.csv"
)

tong_hop = doc_csv(
    thu_muc_panel
    / "kiem_tra_vcf_seldin128_tong_hop.csv"
)

assert len(chi_tiet) == 130

assert len(tong_hop) == 128

tong_hop_theo_rsid = {
    dong["rsid"]: dong
    for dong in tong_hop
}

assert len(tong_hop_theo_rsid) == 128

record_theo_rsid = defaultdict(list)

for dong in chi_tiet:

    record_theo_rsid[dong["rsid"]].append(dong)

assert (
    set(nguon)
    == set(record_theo_rsid)
    == set(tong_hop_theo_rsid)
)

print("=== KIỂM TRA DỮ LIỆU ĐẦU VÀO ===")

print("Số SNP nguồn:", len(nguon))

print("Số record VCF:", len(chi_tiet))

print("Số locus:", len(tong_hop))


# ==========================================
# 4. Khai báo hai locus đã kiểm tra đặc biệt
# ==========================================

locus_dac_biet = {

    "rs10954737": {

        "CHROM": "chr7",

        "POS": "83903731",

        "REF": "T",

        "ALT": "C",

        "VCF_ID": "7:83903731:T:C",

        "VCF_ID_ngoai_panel":
            "7:83903732:T:A",

        "ALT_ngoai_panel": "A",

        "So_o_missing_du_kien": 3
    },

    "rs1503767": {

        "CHROM": "chr12",

        "POS": "118451683",

        "REF": "T",

        "ALT": "G",

        "VCF_ID": "12:118451683:T:G",

        "VCF_ID_ngoai_panel":
            "12:118451684:T:A",

        "ALT_ngoai_panel": "A",

        "So_o_missing_du_kien": 7
    }
}

assert set(locus_dac_biet).issubset(nguon)


# ==========================================
# 5. Xây dựng manifest theo thứ tự nguồn S2
# ==========================================

manifest = []

for stt, (rsid, (a, b)) in enumerate(
    nguon.items(), start=1
):

    records = record_theo_rsid[rsid]

    bao_cao = tong_hop_theo_rsid[rsid]

    # Kiểm tra nhất quán giữa hai báo cáo

    assert len(records) == int(
        bao_cao["So_record_VCF"]
    ), rsid

    assert all(
        d["CHROM"] == bao_cao["CHROM"]
        and d["POS"] == bao_cao["POS"]
        for d in records
    ), rsid

    assert all(
        d["Seldin_allele1"] == a
        and d["Seldin_allele2"] == b
        for d in records
    ), rsid

    assert all(
        "," not in d["ALT"]
        for d in records
    ), rsid

    # Chọn đúng một record biallelic phù hợp

    ung_vien = [
        d for d in records
        if d["Ung_vien_biallelic"] == "True"
    ]

    assert len(ung_vien) == 1, rsid

    assert int(
        bao_cao["So_ung_vien_biallelic"]
    ) == 1, rsid

    dong = ung_vien[0]

    ref = dong["REF"]

    alt = dong["ALT"]

    assert ref in "ACGT" and len(ref) == 1

    assert alt in "ACGT" and len(alt) == 1

    assert ref != alt

    assert dong["REF_khop_Ensembl"] == "True"

    assert ref == dong["Ensembl_REF"]

    assert dong["Phan_loai"] == "Khop_truc_tiep"

    assert {ref, alt} == {a, b}

    palindromic = (
        {a, b} in [{"A", "T"}, {"C", "G"}]
    )

    assert not palindromic, rsid

    # Giá trị mặc định cho locus thông thường

    vcf_id_ngoai_panel = ""

    alt_ngoai_panel = ""

    quy_tac_missing = "GT_khong_day_du"

    so_o_missing_du_kien = 0

    trang_thai = "Dat"

    # ======================================
    # 6. Xử lý hai locus đặc biệt
    # ======================================

    if rsid in locus_dac_biet:

        tt = locus_dac_biet[rsid]

        assert len(records) == 2, rsid

        assert (
            bao_cao["Ket_luan"] == "Can_kiem_tra"
        ), rsid

        # Xác nhận record chính

        for cot in [
            "CHROM",
            "POS",
            "REF",
            "ALT",
            "VCF_ID"
        ]:

            assert dong[cot] == tt[cot], (
                rsid, cot
            )

        # Xác nhận record ngoài panel

        records_khac = [
            d for d in records
            if d["Ung_vien_biallelic"] == "False"
        ]

        assert len(records_khac) == 1, rsid

        record_khac = records_khac[0]

        assert (
            record_khac["VCF_ID"]
            == tt["VCF_ID_ngoai_panel"]
        ), rsid

        assert (
            record_khac["ALT"]
            == tt["ALT_ngoai_panel"]
        ), rsid

        assert record_khac["REF"] == ref

        assert record_khac["ALT"] not in {a, b}

        assert (
            record_khac["Phan_loai"]
            == "Khong_khop_allele"
        ), rsid

        vcf_id_ngoai_panel = record_khac["VCF_ID"]

        alt_ngoai_panel = record_khac["ALT"]

        quy_tac_missing = (
            "GT_khong_day_du_hoac_mang_ALT_ngoai_panel"
        )

        so_o_missing_du_kien = (
            tt["So_o_missing_du_kien"]
        )

        trang_thai = "Dat_co_quy_tac_missing"

    else:

        assert len(records) == 1, rsid

        assert bao_cao["Ket_luan"] == "Dat", rsid

    # ======================================
    # 7. Tạo bản ghi manifest
    # ======================================

    manifest.append({

        "Panel": "Seldin128",

        "STT": stt,

        "rsid": rsid,

        "GenomeBuild": "GRCh38",

        "CHROM": dong["CHROM"],

        "POS": int(dong["POS"]),

        "REF": ref,

        "ALT": alt,

        "VCF_ID": dong["VCF_ID"],

        "Seldin_allele1": a,

        "Seldin_allele2": b,

        "Ensembl_alleles": dong["Ensembl_alleles"],

        "Palindromic": palindromic,

        "Huong_allele_Seldin":
            "Phu_hop_mach_thuan",

        "Allele_ma_hoa": alt,

        "Phuong_phap_ma_hoa": "ALT_dosage",

        "So_record_VCF": len(records),

        "VCF_ID_ngoai_panel": vcf_id_ngoai_panel,

        "ALT_ngoai_panel": alt_ngoai_panel,

        "Quy_tac_missing": quy_tac_missing,

        "So_o_missing_bo_sung_du_kien":
            so_o_missing_du_kien,

        "Trang_thai_mapping": trang_thai
    })


# ==========================================
# 8. Kiểm chứng manifest cuối cùng
# ==========================================

assert len(manifest) == 128

assert len({
    d["rsid"] for d in manifest
}) == 128

assert len({
    d["VCF_ID"] for d in manifest
}) == 128

assert len({
    (d["CHROM"], d["POS"])
    for d in manifest
}) == 128

assert [
    d["rsid"] for d in manifest
] == list(nguon)

assert {
    d["CHROM"] for d in manifest
} == {
    f"chr{i}" for i in range(1, 23)
}

assert all(
    d["Allele_ma_hoa"] == d["ALT"]
    for d in manifest
)

thong_ke_trang_thai = Counter(
    d["Trang_thai_mapping"]
    for d in manifest
)

assert thong_ke_trang_thai["Dat"] == 126

assert (
    thong_ke_trang_thai["Dat_co_quy_tac_missing"]
    == 2
)

so_o_missing = sum(
    d["So_o_missing_bo_sung_du_kien"]
    for d in manifest
)

assert so_o_missing == 10


# ==========================================
# 9. Lưu manifest chính thức
# ==========================================

file_dau_ra = (
    thu_muc_panel
    / "manifest_seldin128_chinh_thuc.csv"
)

with file_dau_ra.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(manifest[0].keys())
    )

    writer.writeheader()

    writer.writerows(manifest)


# ==========================================
# 10. Tổng hợp kết quả
# ==========================================

print("\n=== MANIFEST SELDIN-128 CHÍNH THỨC ===")

print("Tổng số SNP:", len(manifest))

print("Số NST:", len({
    d["CHROM"] for d in manifest
}))

print("Số Palindromic SNP:", sum(
    d["Palindromic"]
    for d in manifest
))

print("\nTrạng thái mapping:")

for ten, n in sorted(
    thong_ke_trang_thai.items()
):

    print(ten, ":", n)

print("\nQuan hệ allele1 với REF/ALT:")

print("Seldin allele1 là REF:", sum(
    d["Seldin_allele1"] == d["REF"]
    for d in manifest
))

print("Seldin allele1 là ALT:", sum(
    d["Seldin_allele1"] == d["ALT"]
    for d in manifest
))

print("\n=== HAI LOCUS ĐẶC BIỆT ===")

for dong in manifest:

    if dong["rsid"] in locus_dac_biet:

        print(
            dong["rsid"],
            "| Record chính:", dong["VCF_ID"],
            "| Record ngoài panel:",
            dong["VCF_ID_ngoai_panel"],
            "| Missing bổ sung dự kiến:",
            dong["So_o_missing_bo_sung_du_kien"]
        )

print("\nSố cá thể dự kiến: 3202")

print("Kích thước ma trận dự kiến: 3202 x 128")

print("Tổng số ô dự kiến:", 3202 * 128)

print("Số ô missing bổ sung dự kiến:", so_o_missing)

print(
    "Tỷ lệ missing bổ sung dự kiến:",
    f"{100 * so_o_missing / (3202 * 128):.6f}%"
)

print("\nFile đầu ra:", file_dau_ra)

print("TẠO MANIFEST SELDIN-128: THÀNH CÔNG")

print("Chưa trích xuất hoặc thay đổi genotype.")

print("Không thay đổi dữ liệu nguồn.")

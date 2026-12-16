
from pathlib import Path
from collections import Counter
import csv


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

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Hàm đọc và kiểm chứng manifest
# ==========================================

def doc_manifest(ten_file, so_snp):

    duong_dan = thu_muc_panel / ten_file

    with duong_dan.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        du_lieu = list(csv.DictReader(file))

    assert len(du_lieu) == so_snp, ten_file

    theo_rsid = {
        dong["rsid"]: dong
        for dong in du_lieu
    }

    assert len(theo_rsid) == so_snp

    assert len({
        dong["VCF_ID"]
        for dong in du_lieu
    }) == so_snp

    assert len({
        (dong["CHROM"], int(dong["POS"]))
        for dong in du_lieu
    }) == so_snp

    assert [
        int(dong["STT"])
        for dong in du_lieu
    ] == list(range(1, so_snp + 1))

    for dong in du_lieu:

        assert dong["GenomeBuild"] == "GRCh38"

        assert dong["CHROM"] in {
            f"chr{i}" for i in range(1, 23)
        }

        assert int(dong["POS"]) > 0

        assert dong["REF"] in {"A", "C", "G", "T"}

        assert dong["ALT"] in {"A", "C", "G", "T"}

        assert dong["REF"] != dong["ALT"]

        assert dong["Allele_ma_hoa"] == dong["ALT"]

        assert (
            dong["Phuong_phap_ma_hoa"]
            == "ALT_dosage"
        )

    return theo_rsid


# ==========================================
# 3. Đọc ba manifest chính thức
# ==========================================

kidd = doc_manifest(
    "manifest_kidd55_chinh_thuc.csv",
    55
)

seldin = doc_manifest(
    "manifest_seldin128_chinh_thuc.csv",
    128
)

gabara = doc_manifest(
    "manifest_gabara5_chinh_thuc.csv",
    5
)

tap_kidd = set(kidd)

tap_seldin = set(seldin)

tap_gabara = set(gabara)

tap_hop = (
    tap_kidd | tap_seldin | tap_gabara
)

assert len(tap_kidd & tap_seldin) == 13

assert tap_gabara.issubset(tap_kidd)

assert not (tap_gabara & tap_seldin)

assert len(tap_hop) == 170

print("=== KIỂM TRA MANIFEST ĐẦU VÀO ===")

print("Gabara-5:", len(gabara))

print("Kidd-55:", len(kidd))

print("Seldin-128:", len(seldin))

print("Số SNP duy nhất:", len(tap_hop))


# ==========================================
# 4. Kiểm tra các SNP xuất hiện ở nhiều panel
# ==========================================

cac_cot_doi_chieu = [
    "GenomeBuild",
    "CHROM",
    "POS",
    "REF",
    "ALT",
    "VCF_ID",
    "Ensembl_alleles",
    "Palindromic",
    "Allele_ma_hoa",
    "Phuong_phap_ma_hoa"
]


def doi_chieu(dong1, dong2):

    assert dong1["rsid"] == dong2["rsid"]

    for cot in cac_cot_doi_chieu:

        assert dong1[cot] == dong2[cot], (
            dong1["rsid"],
            cot,
            dong1[cot],
            dong2[cot]
        )


for rsid in tap_kidd & tap_seldin:

    doi_chieu(kidd[rsid], seldin[rsid])

    assert (
        seldin[rsid]["Quy_tac_missing"]
        == "GT_khong_day_du"
    )


for rsid in tap_gabara:

    doi_chieu(kidd[rsid], gabara[rsid])

    assert (
        gabara[rsid]["Quy_tac_missing"]
        == "GT_khong_day_du"
    )


print("\nĐối chiếu 13 SNP chung Kidd-Seldin: ĐẠT")

print("Đối chiếu 5 SNP Gabara-Kidd: ĐẠT")


# ==========================================
# 5. Xây dựng thứ tự SNP kết hợp
# ==========================================

# Giữ thứ tự Kidd-55 trước.
# Bổ sung các SNP chỉ thuộc Seldin-128.

danh_sach_rsid = list(kidd)

danh_sach_rsid.extend(
    rsid
    for rsid in seldin
    if rsid not in kidd
)

assert len(danh_sach_rsid) == 170

assert set(danh_sach_rsid) == tap_hop


# ==========================================
# 6. Xây dựng manifest kết hợp
# ==========================================

manifest = []

for stt, rsid in enumerate(
    danh_sach_rsid, start=1
):

    # Lấy thông tin biến thể đã kiểm chứng

    if rsid in kidd:

        dong = kidd[rsid]

    else:

        dong = seldin[rsid]

    # Xác định thành viên panel

    thuoc_gabara = int(rsid in gabara)

    thuoc_kidd = int(rsid in kidd)

    thuoc_seldin = int(rsid in seldin)

    # Giữ thứ tự SNP trong từng panel

    stt_gabara = (
        gabara[rsid]["STT"]
        if thuoc_gabara else ""
    )

    stt_kidd = (
        kidd[rsid]["STT"]
        if thuoc_kidd else ""
    )

    stt_seldin = (
        seldin[rsid]["STT"]
        if thuoc_seldin else ""
    )

    # Quy tắc missing mặc định

    so_record = 1

    vcf_id_ngoai_panel = ""

    alt_ngoai_panel = ""

    quy_tac_missing = "GT_khong_day_du"

    so_o_missing_du_kien = 0

    # Kế thừa quy tắc từ manifest Seldin

    if thuoc_seldin:

        dong_seldin = seldin[rsid]

        so_record = int(
            dong_seldin["So_record_VCF"]
        )

        vcf_id_ngoai_panel = (
            dong_seldin["VCF_ID_ngoai_panel"]
        )

        alt_ngoai_panel = (
            dong_seldin["ALT_ngoai_panel"]
        )

        quy_tac_missing = (
            dong_seldin["Quy_tac_missing"]
        )

        so_o_missing_du_kien = int(
            dong_seldin[
                "So_o_missing_bo_sung_du_kien"
            ]
        )

    manifest.append({

        "STT": stt,

        "rsid": rsid,

        "GenomeBuild": dong["GenomeBuild"],

        "CHROM": dong["CHROM"],

        "POS": int(dong["POS"]),

        "REF": dong["REF"],

        "ALT": dong["ALT"],

        "VCF_ID": dong["VCF_ID"],

        "Ensembl_alleles": dong["Ensembl_alleles"],

        "Palindromic": dong["Palindromic"],

        "Allele_ma_hoa": dong["Allele_ma_hoa"],

        "Phuong_phap_ma_hoa":
            dong["Phuong_phap_ma_hoa"],

        "Gabara5": thuoc_gabara,

        "Kidd55": thuoc_kidd,

        "Seldin128": thuoc_seldin,

        "STT_Gabara5": stt_gabara,

        "STT_Kidd55": stt_kidd,

        "STT_Seldin128": stt_seldin,

        "So_record_VCF": so_record,

        "VCF_ID_ngoai_panel":
            vcf_id_ngoai_panel,

        "ALT_ngoai_panel": alt_ngoai_panel,

        "Quy_tac_missing": quy_tac_missing,

        "So_o_missing_bo_sung_du_kien":
            so_o_missing_du_kien
    })


# ==========================================
# 7. Kiểm chứng manifest kết hợp
# ==========================================

assert len(manifest) == 170

assert len({
    d["rsid"] for d in manifest
}) == 170

assert len({
    (d["CHROM"], d["POS"])
    for d in manifest
}) == 170

assert len({
    d["VCF_ID"] for d in manifest
}) == 170

assert len({
    d["CHROM"] for d in manifest
}) == 22


# Kiểm tra khả năng khôi phục từng panel

for ten_panel, manifest_goc in [
    ("Gabara5", gabara),
    ("Kidd55", kidd),
    ("Seldin128", seldin)
]:

    cac_dong = [
        d for d in manifest
        if d[ten_panel] == 1
    ]

    cac_dong.sort(
        key=lambda d: int(
            d[f"STT_{ten_panel}"]
        )
    )

    assert [
        d["rsid"] for d in cac_dong
    ] == list(manifest_goc)

    print(
        f"Khôi phục panel {ten_panel}:",
        len(cac_dong),
        "SNP - ĐẠT"
    )


# ==========================================
# 8. Kiểm tra các nhóm thành viên panel
# ==========================================

thong_ke_thanh_vien = Counter(

    (
        d["Gabara5"],
        d["Kidd55"],
        d["Seldin128"]
    )

    for d in manifest
)

assert thong_ke_thanh_vien == {
    (1, 1, 0): 5,
    (0, 1, 0): 37,
    (0, 1, 1): 13,
    (0, 0, 1): 115
}


# ==========================================
# 9. Kiểm tra quy tắc missing
# ==========================================

locus_dac_biet = [
    d for d in manifest
    if d["Quy_tac_missing"]
    != "GT_khong_day_du"
]

assert {
    d["rsid"] for d in locus_dac_biet
} == {
    "rs10954737",
    "rs1503767"
}

so_o_missing = sum(
    d["So_o_missing_bo_sung_du_kien"]
    for d in manifest
)

assert so_o_missing == 10

vcf_id_chinh = {
    d["VCF_ID"] for d in manifest
}

vcf_id_phu = set()

for dong in manifest:

    if dong["rsid"] in {
        "rs10954737", "rs1503767"
    }:

        assert dong["So_record_VCF"] == 2

        assert dong["VCF_ID_ngoai_panel"]

        assert dong["ALT_ngoai_panel"] == "A"

        assert dong["ALT_ngoai_panel"] not in {
            dong["REF"], dong["ALT"]
        }

        assert dong["Quy_tac_missing"] == (
            "GT_khong_day_du_hoac_mang_ALT_ngoai_panel"
        )

        assert dong["VCF_ID_ngoai_panel"] not in vcf_id_phu

        vcf_id_phu.add(
            dong["VCF_ID_ngoai_panel"]
        )

    else:

        assert dong["So_record_VCF"] == 1

        assert not dong["VCF_ID_ngoai_panel"]

        assert not dong["ALT_ngoai_panel"]

        assert dong["Quy_tac_missing"] == "GT_khong_day_du"

        assert dong["So_o_missing_bo_sung_du_kien"] == 0

assert len(vcf_id_phu) == 2

assert not (vcf_id_chinh & vcf_id_phu)

tong_record_can_doc = sum(
    d["So_record_VCF"]
    for d in manifest
)

assert tong_record_can_doc == 172

so_palindromic = sum(
    {d["REF"], d["ALT"]} in [
        {"A", "T"},
        {"C", "G"}
    ]
    for d in manifest
)

assert so_palindromic == 4


# ==========================================
# 10. Lưu manifest kết hợp chính thức
# ==========================================

file_dau_ra = (
    thu_muc_panel
    / "manifest_ket_hop170_chinh_thuc.csv"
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
# 11. Tổng hợp kết quả
# ==========================================

print("\n=== MANIFEST KẾT HỢP CHÍNH THỨC ===")

print("Tổng số SNP:", len(manifest))

print("Số NST:", len({
    d["CHROM"] for d in manifest
}))

print("Số Palindromic SNP:", so_palindromic)

print("\n=== THÀNH VIÊN PANEL ===")

print("Gabara-5:", sum(
    d["Gabara5"] for d in manifest
))

print("Kidd-55:", sum(
    d["Kidd55"] for d in manifest
))

print("Seldin-128:", sum(
    d["Seldin128"] for d in manifest
))

print("\nGabara | Kidd | Seldin | So SNP")

for nhom, n in sorted(
    thong_ke_thanh_vien.items()
):

    print(*nhom, "|", n)


print("\n=== LOCUS ĐẶC BIỆT ===")

for dong in locus_dac_biet:

    print(
        dong["rsid"],
        "| Record chính:", dong["VCF_ID"],
        "| Record phụ:",
        dong["VCF_ID_ngoai_panel"],
        "| Missing bổ sung dự kiến:",
        dong["So_o_missing_bo_sung_du_kien"]
    )


print("\n=== KÍCH THƯỚC DỮ LIỆU DỰ KIẾN ===")

print("Số cá thể:", 3202)

print("Số record VCF chính:", len(vcf_id_chinh))

print("Số record VCF phụ:", len(vcf_id_phu))

print("Tổng record VCF cần đọc:", tong_record_can_doc)

print("Ma trận genotype: 3202 x 170")

print("Tổng số ô genotype:", 3202 * 170)

print("Missing bổ sung dự kiến:", so_o_missing)

print(
    "Tỷ lệ missing bổ sung dự kiến:",
    f"{100 * so_o_missing / (3202 * 170):.6f}%"
)

print("\nFile đầu ra:", file_dau_ra)

print("TẠO MANIFEST KẾT HỢP: THÀNH CÔNG")

print("Không thay đổi ba manifest nguồn.")

print("Chưa trích xuất genotype.")

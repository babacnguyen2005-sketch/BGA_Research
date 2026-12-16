
from pathlib import Path
from collections import Counter
import csv


# ==========================================
# 1. Xác định thư mục gốc và hàm đọc CSV
# ==========================================

def tim_thu_muc_goc():
    for thu_muc in Path(__file__).resolve().parents:
        if all(
            (thu_muc / ten).is_dir()
            for ten in ["data", "configs", "scripts", "metadata"]
        ):
            return thu_muc

    raise FileNotFoundError(
        "Không tìm thấy thư mục gốc dự án."
    )


def doc_manifest(duong_dan, so_snp):

    with duong_dan.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        du_lieu = list(csv.DictReader(file))

    assert len(du_lieu) == so_snp, duong_dan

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

    for dong in du_lieu:

        assert dong["GenomeBuild"] == "GRCh38"

        assert dong["REF"] in {"A", "C", "G", "T"}

        assert dong["ALT"] in {"A", "C", "G", "T"}

        assert dong["REF"] != dong["ALT"]

        assert dong["Allele_ma_hoa"] == dong["ALT"]

        assert (
            dong["Phuong_phap_ma_hoa"] == "ALT_dosage"
        )

    return theo_rsid


thu_muc_goc = tim_thu_muc_goc()

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Đọc hai manifest chính thức
# ==========================================

kidd = doc_manifest(
    thu_muc_panel / "manifest_kidd55_chinh_thuc.csv",
    55
)

seldin = doc_manifest(
    thu_muc_panel / "manifest_seldin128_chinh_thuc.csv",
    128
)

tap_kidd = set(kidd)

tap_seldin = set(seldin)

snp_chung = tap_kidd & tap_seldin

snp_hop = tap_kidd | tap_seldin

snp_rieng_kidd = tap_kidd - tap_seldin

snp_rieng_seldin = tap_seldin - tap_kidd

print("=== SO SÁNH DANH SÁCH SNP ===")

print("Kidd-55:", len(tap_kidd))

print("Seldin-128:", len(tap_seldin))

print("SNP chung:", len(snp_chung))

print("SNP riêng Kidd:", len(snp_rieng_kidd))

print("SNP riêng Seldin:", len(snp_rieng_seldin))

print("Phần hợp:", len(snp_hop))

assert len(snp_chung) == 13

assert len(snp_hop) == 170

assert len(snp_rieng_kidd) == 42

assert len(snp_rieng_seldin) == 115


# ==========================================
# 3. Đối chiếu các trường của 13 SNP chung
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

thong_ke = Counter()

bat_thuong = []

print("\n=== KIỂM CHỨNG 13 SNP CHUNG ===")

for rsid in sorted(snp_chung):

    dong_kidd = kidd[rsid]

    dong_seldin = seldin[rsid]

    cot_khong_khop = []

    for cot in cac_cot_doi_chieu:

        if dong_kidd[cot] == dong_seldin[cot]:

            thong_ke[cot] += 1

        else:

            cot_khong_khop.append(cot)

            bat_thuong.append((
                rsid,
                cot,
                dong_kidd[cot],
                dong_seldin[cot]
            ))

    # Đối chiếu allele theo từng nguồn công bố

    allele_kidd = (
        dong_kidd["Kidd_allele1"],
        dong_kidd["Kidd_allele2"]
    )

    allele_seldin = (
        dong_seldin["Seldin_allele1"],
        dong_seldin["Seldin_allele2"]
    )

    if allele_kidd == allele_seldin:

        quan_he_allele = "Khop_thu_tu"

    elif set(allele_kidd) == set(allele_seldin):

        quan_he_allele = "Dao_thu_tu"

    else:

        quan_he_allele = "Khong_khop"

        bat_thuong.append((
            rsid,
            "Allele_nguon",
            allele_kidd,
            allele_seldin
        ))

    thong_ke[quan_he_allele] += 1

    # Kiểm tra quy tắc missing đặc biệt

    if (
        dong_seldin["Quy_tac_missing"]
        != "GT_khong_day_du"
        or dong_seldin["VCF_ID_ngoai_panel"]
        or dong_seldin["ALT_ngoai_panel"]
        or int(dong_seldin[
            "So_o_missing_bo_sung_du_kien"
        ]) != 0
    ):

        bat_thuong.append((
            rsid,
            "Can_doi_chieu_quy_tac_missing"
        ))

    print(
        rsid,
        "| Kidd:", "/".join(allele_kidd),
        "| Seldin:", "/".join(allele_seldin),
        "| REF/ALT:",
        f'{dong_seldin["REF"]}/{dong_seldin["ALT"]}',
        "|", quan_he_allele,
        "| Cột không khớp:", cot_khong_khop
    )


# ==========================================
# 4. Kiểm tra locus và VCF_ID trong phần hợp
# ==========================================

# Chỉ tạo bảng tạm trong bộ nhớ.
# Chưa tạo manifest kết hợp chính thức.

snp_ket_hop = dict(kidd)

for rsid in snp_rieng_seldin:

    snp_ket_hop[rsid] = seldin[rsid]

theo_locus = {}

theo_vcf_id = {}

for rsid, dong in snp_ket_hop.items():

    locus = (
        dong["CHROM"],
        int(dong["POS"])
    )

    vcf_id = dong["VCF_ID"]

    if locus in theo_locus:

        bat_thuong.append((
            "Trung_locus",
            rsid,
            theo_locus[locus],
            locus
        ))

    else:

        theo_locus[locus] = rsid

    if vcf_id in theo_vcf_id:

        bat_thuong.append((
            "Trung_VCF_ID",
            rsid,
            theo_vcf_id[vcf_id],
            vcf_id
        ))

    else:

        theo_vcf_id[vcf_id] = rsid


# ==========================================
# 5. Kiểm tra các locus có quy tắc riêng
# ==========================================

snp_dac_biet = {
    rsid
    for rsid, dong in seldin.items()
    if dong["Quy_tac_missing"]
    != "GT_khong_day_du"
}

so_o_missing = sum(
    int(dong["So_o_missing_bo_sung_du_kien"])
    for dong in seldin.values()
)

print("\n=== LOCUS CÓ QUY TẮC MISSING RIÊNG ===")

print("Danh sách:", sorted(snp_dac_biet))

print(
    "Số locus đặc biệt thuộc phần giao:",
    len(snp_dac_biet & snp_chung)
)

print("Missing bổ sung dự kiến:", so_o_missing)

assert snp_dac_biet == {
    "rs10954737",
    "rs1503767"
}

assert not (snp_dac_biet & snp_chung)

assert so_o_missing == 10


# ==========================================
# 6. Tổng hợp kết quả
# ==========================================

print("\n=== TỔNG HỢP ĐỐI CHIẾU ===")

for cot in cac_cot_doi_chieu:

    print(
        f"{cot}:",
        f"{thong_ke[cot]}/{len(snp_chung)}"
    )

print(
    "Allele nguồn khớp thứ tự:",
    thong_ke["Khop_thu_tu"]
)

print(
    "Allele nguồn đảo thứ tự:",
    thong_ke["Dao_thu_tu"]
)

print(
    "Allele nguồn không khớp:",
    thong_ke["Khong_khop"]
)

print("Số rsID duy nhất:", len(snp_ket_hop))

print("Số locus duy nhất:", len(theo_locus))

print("Số VCF_ID duy nhất:", len(theo_vcf_id))

print("\n=== BẤT THƯỜNG ===")

for dong in bat_thuong:

    print(dong)

print("Tổng số bất thường:", len(bat_thuong))

assert not bat_thuong, (
    "Phát hiện bất thường giữa hai manifest."
)

assert len(snp_ket_hop) == 170

assert len(theo_locus) == 170

assert len(theo_vcf_id) == 170

assert all(
    thong_ke[cot] == 13
    for cot in cac_cot_doi_chieu
)

assert (
    thong_ke["Khop_thu_tu"]
    + thong_ke["Dao_thu_tu"]
) == 13

print("\n=== KÍCH THƯỚC DỮ LIỆU DỰ KIẾN ===")

print("Kidd-55:", 3202 * 55, "ô")

print("Seldin-128:", 3202 * 128, "ô")

print("Phần hợp:", 3202 * 170, "ô")

print("\nĐỐI CHIẾU HAI MANIFEST: ĐẠT")

print("Không thay đổi hai manifest chính thức.")

print("Chưa tạo ma trận genotype kết hợp.")

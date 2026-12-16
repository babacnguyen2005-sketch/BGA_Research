
from pathlib import Path
from collections import defaultdict, Counter
import subprocess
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

thu_muc_raw = thu_muc_goc / "data/raw"

thu_muc_panel = thu_muc_goc / "data/processed/panels"

bcftools = Path(r"C:\msys64\ucrt64\bin\bcftools.exe")

assert bcftools.is_file()


# ==========================================
# 2. Đọc tọa độ GRCh38 đã kiểm chứng
# ==========================================

file_toa_do = (
    thu_muc_panel / "panel_grch38_positions.csv"
)

with file_toa_do.open(encoding="utf-8-sig") as file:

    danh_sach_snp = [
        dong for dong in csv.DictReader(file)
        if dong["panel"] == "Kidd55"
    ]

assert len(danh_sach_snp) == 55

assert len({
    dong["rsid"] for dong in danh_sach_snp
}) == 55

snp_theo_nst = defaultdict(list)

for dong in danh_sach_snp:

    assert dong["mapped"] == "True"
    assert dong["chrom_concordant"] == "True"

    nst = int(dong["grch38_chrom"])

    snp_theo_nst[nst].append(dong)

assert len(snp_theo_nst) == 21


# ==========================================
# 3. Hàm truy vấn VCF theo nhiễm sắc thể
# ==========================================

def truy_van_vcf(nst, danh_sach):

    ten_file = (
        f"1kGP_high_coverage_Illumina.chr{nst}"
        ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )

    file_vcf = thu_muc_raw / ten_file

    assert file_vcf.is_file()

    assert Path(str(file_vcf) + ".tbi").is_file()

    cac_vi_tri = sorted({
        int(dong["grch38_pos"])
        for dong in danh_sach
    })

    vung_truy_van = ",".join(
        f"chr{nst}:{pos}-{pos}"
        for pos in cac_vi_tri
    )

    lenh = [
        str(bcftools),
        "query",
        "-r", vung_truy_van,
        "--regions-overlap", "0",
        "-f", r"%CHROM\t%POS\t%ID\t%REF\t%ALT\n",
        str(file_vcf)
    ]

    ket_qua = subprocess.run(
        lenh,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True
    )

    if ket_qua.stderr.strip():

        print("Thông báo bcftools:")

        print(ket_qua.stderr.strip())

    bien_the_theo_vi_tri = defaultdict(list)

    for dong in ket_qua.stdout.splitlines():

        if not dong.strip():
            continue

        chrom, pos, variant_id, ref, alt = (
            dong.split("\t")
        )

        pos = int(pos)

        assert chrom == f"chr{nst}"

        assert pos in cac_vi_tri

        bien_the_theo_vi_tri[pos].append({

            "VCF_ID": variant_id,
            "REF": ref,
            "ALT": alt
        })

    return bien_the_theo_vi_tri


# ==========================================
# 4. Hàm phân loại allele
# ==========================================

bo_sung = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C"
}

def phan_loai_allele(tap_kidd, ref, alt):

    tap_kidd_bo_sung = {
        bo_sung[a] for a in tap_kidd
    }

    cac_allele = [ref] + alt.split(",")

    tap_vcf = set(cac_allele)

    # Không phải record SNP thuần túy
    if not all(
        len(a) == 1 and a in bo_sung
        for a in cac_allele
    ):

        return "Khong_phai_SNP_thuan"

    if len(tap_vcf) != len(cac_allele):

        return "Allele_trung_lap"

    if len(cac_allele) == 2:

        if tap_vcf == tap_kidd:

            if tap_kidd == tap_kidd_bo_sung:

                return "Biallelic_doi_xung"

            return "Biallelic_khop_truc_tiep"

        elif tap_vcf == tap_kidd_bo_sung:

            return "Biallelic_khop_bo_sung"

        else:

            return "Biallelic_khong_khop"

    elif len(cac_allele) > 2:

        if (
            tap_kidd.issubset(tap_vcf)
            or tap_kidd_bo_sung.issubset(tap_vcf)
        ):

            return "Multiallelic_co_cap_Kidd"

        else:

            return "Multiallelic_khong_khop"

    return "Khong_hop_le"


# ==========================================
# 5. Truy vấn và kiểm chứng từng locus
# ==========================================

chi_tiet_bien_the = []

tong_hop_snp = []

thong_ke_allele = Counter()

thong_ke_locus = Counter()

print("=== KIỂM CHỨNG KIDD-55 TRONG VCF ===")

for nst, danh_sach in sorted(snp_theo_nst.items()):

    print(f"\n=== NHIỄM SẮC THỂ {nst} ===")

    bien_the = truy_van_vcf(nst, danh_sach)

    for snp in sorted(
        danh_sach,
        key=lambda x: int(x["grch38_pos"])
    ):

        rsid = snp["rsid"]

        pos = int(snp["grch38_pos"])

        a = snp["source_allele1"]

        b = snp["source_allele2"]

        tap_kidd = {a, b}

        assert len(tap_kidd) == 2
        assert tap_kidd.issubset(set(bo_sung))

        ref_ensembl = (
            snp["ensembl_alleles"].split("/")[0]
        )

        cac_record = bien_the.get(pos, [])

        so_ung_vien = 0

        so_multiallelic = 0

        print(
            f"\n{rsid} | chr{nst}:{pos}",
            "| Kidd:", f"{a}/{b}",
            "| Số record:", len(cac_record)
        )

        for record in cac_record:

            ref = record["REF"]

            alt = record["ALT"]

            trang_thai = phan_loai_allele(
                tap_kidd, ref, alt
            )

            ref_khop = ref == ref_ensembl

            rsid_khop = rsid in (
                record["VCF_ID"].split(";")
            )

            la_ung_vien = (
                trang_thai in {
                    "Biallelic_khop_truc_tiep",
                    "Biallelic_khop_bo_sung",
                    "Biallelic_doi_xung"
                }
                and ref_khop
            )

            so_ung_vien += int(la_ung_vien)

            if trang_thai.startswith("Multiallelic"):

                so_multiallelic += 1

            thong_ke_allele[trang_thai] += 1

            ban_ghi = {

                "rsid": rsid,
                "CHROM": f"chr{nst}",
                "POS": pos,

                "Kidd_allele1": a,
                "Kidd_allele2": b,

                "Ensembl_alleles": (
                    snp["ensembl_alleles"]
                ),

                "Ensembl_REF": ref_ensembl,

                "VCF_ID": record["VCF_ID"],
                "REF": ref,
                "ALT": alt,

                "REF_khop_Ensembl": ref_khop,

                "rsID_khop": rsid_khop,

                "Phan_loai": trang_thai,

                "Ung_vien_biallelic": la_ung_vien
            }

            chi_tiet_bien_the.append(ban_ghi)

            print(
                "  ID:", record["VCF_ID"],
                "| REF:", ref,
                "| ALT:", alt,
                "| REF khớp:", ref_khop,
                "| rsID khớp:", rsid_khop,
                "|", trang_thai
            )

        # Phân loại kết quả ở cấp locus

        if not cac_record:

            ket_luan = "Khong_tim_thay"

        elif so_ung_vien > 1:

            ket_luan = "Nhieu_ung_vien"

        elif so_ung_vien == 1:

            if len(cac_record) == 1:

                ket_luan = "Mot_ung_vien_biallelic"

            else:

                ket_luan = (
                    "Mot_ung_vien_co_record_khac"
                )

        else:

            ket_luan = "Chua_co_ung_vien_biallelic"

        thong_ke_locus[ket_luan] += 1

        tong_hop_snp.append({

            "rsid": rsid,

            "CHROM": f"chr{nst}",

            "POS": pos,

            "So_record_VCF": len(cac_record),

            "So_ung_vien_biallelic": so_ung_vien,

            "So_record_multiallelic": so_multiallelic,

            "Ket_luan": ket_luan
        })


# ==========================================
# 6. Tổng hợp kết quả
# ==========================================

assert len(tong_hop_snp) == 55

assert sum(thong_ke_locus.values()) == 55

print("\n=== THỐNG KÊ THEO RECORD VCF ===")

for ten, so_luong in sorted(
    thong_ke_allele.items()
):

    print(f"{ten}: {so_luong}")

print("\n=== THỐNG KÊ THEO LOCUS KIDD-55 ===")

for ten, so_luong in sorted(
    thong_ke_locus.items()
):

    print(f"{ten}: {so_luong}")

print("\nTổng locus đã truy vấn:", len(tong_hop_snp))

print("Tổng record VCF:", len(chi_tiet_bien_the))

print(
    "Số locus tìm thấy:",
    sum(
        x["So_record_VCF"] > 0
        for x in tong_hop_snp
    )
)

print(
    "Số locus có đúng một ứng viên biallelic:",
    sum(
        x["So_ung_vien_biallelic"] == 1
        for x in tong_hop_snp
    )
)

print("\n=== LOCUS CẦN KIỂM TRA THÊM ===")

for dong in tong_hop_snp:

    if dong["Ket_luan"] != "Mot_ung_vien_biallelic":

        print(dong)


# ==========================================
# 7. Lưu kết quả kiểm chứng
# ==========================================

def luu_csv(ten_file, du_lieu):

    if not du_lieu:

        print("Không có dữ liệu:", ten_file)

        return

    duong_dan = thu_muc_panel / ten_file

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


luu_csv(
    "kiem_tra_vcf_kidd55_chi_tiet.csv",
    chi_tiet_bien_the
)

luu_csv(
    "kiem_tra_vcf_kidd55_tong_hop.csv",
    tong_hop_snp
)

print("\nHOÀN THÀNH TRUY VẤN 55 LOCUS KIDD-55.")

print("Chưa chốt manifest và chưa trích xuất genotype.")

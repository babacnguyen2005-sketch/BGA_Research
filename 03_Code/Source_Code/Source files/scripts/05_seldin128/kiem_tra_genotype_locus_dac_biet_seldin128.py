
from pathlib import Path
from collections import Counter
import subprocess
import re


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

thu_muc_raw = thu_muc_goc / "data/raw"

bcftools = Path(
    r"C:\msys64\ucrt64\bin\bcftools.exe"
)

assert bcftools.is_file()


# ==========================================
# 2. Khai báo hai locus cần kiểm chứng
# ==========================================

danh_sach_locus = [
    {
        "rsid": "rs10954737",
        "nst": "7",
        "pos": 83903731,
        "ref": "T",
        "alt_seldin": "C",
        "alt_khac": "A"
    },
    {
        "rsid": "rs1503767",
        "nst": "12",
        "pos": 118451683,
        "ref": "T",
        "alt_seldin": "G",
        "alt_khac": "A"
    }
]


# ==========================================
# 3. Hàm phân loại ALT dosage
# ==========================================

def tinh_dosage(gt):

    allele = re.split(r"[|/]", gt)

    # Kiểm tra genotype lưỡng bội

    if len(allele) != 2:

        return "Bat_thuong"

    if not all(
        a in {"0", "1", "."}
        for a in allele
    ):

        return "Bat_thuong"

    # Thiếu toàn bộ genotype

    if allele == [".", "."]:

        return "Thieu_toan_bo"

    # Thiếu một allele

    if "." in allele:

        return "Thieu_mot_allele"

    # Đếm số bản sao ALT

    return allele.count("1")


# ==========================================
# 4. Truy vấn genotype của từng locus
# ==========================================

danh_sach_mau_chuan = None

for locus in danh_sach_locus:

    rsid = locus["rsid"]

    nst = locus["nst"]

    pos = locus["pos"]

    vcf = thu_muc_raw / (
        f"1kGP_high_coverage_Illumina.chr{nst}."
        "filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )

    assert vcf.is_file()

    print("\n" + "=" * 60)

    print("SNP:", rsid)

    print("Vị trí:", f"chr{nst}:{pos}")

    lenh = [
        str(bcftools),
        "query",
        "-r", f"chr{nst}:{pos}-{pos}",
        "--regions-overlap", "0",
        "-f",
        r"%CHROM\t%POS\t%ID\t%REF\t%ALT\t%FILTER[\t%SAMPLE=%GT]\n",
        str(vcf)
    ]

    ket_qua = subprocess.run(
        lenh,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if ket_qua.stderr.strip():

        print(ket_qua.stderr.strip())

    if ket_qua.returncode != 0:

        raise RuntimeError(
            f"bcftools thất bại tại {rsid}"
        )

    cac_dong = ket_qua.stdout.splitlines()

    assert len(cac_dong) == 2, (
        f"Số record ngoài dự kiến: {rsid}"
    )

    record_theo_alt = {}


    # ======================================
    # 5. Đọc từng record
    # ======================================

    for dong in cac_dong:

        cac_cot = dong.split("\t")

        chrom, vi_tri, vcf_id, ref, alt, bo_loc = (
            cac_cot[:6]
        )

        assert chrom == f"chr{nst}"

        assert int(vi_tri) == pos

        assert ref == locus["ref"]

        assert alt in {
            locus["alt_seldin"],
            locus["alt_khac"]
        }

        assert alt not in record_theo_alt

        danh_sach_mau = []

        genotype = {}

        for gia_tri in cac_cot[6:]:

            sample_id, gt = gia_tri.split("=", 1)

            assert sample_id not in genotype

            danh_sach_mau.append(sample_id)

            genotype[sample_id] = gt

        assert len(genotype) == 3202

        # Kiểm tra thứ tự mẫu giữa cả 4 record

        if danh_sach_mau_chuan is None:

            danh_sach_mau_chuan = danh_sach_mau

        else:

            assert (
                danh_sach_mau == danh_sach_mau_chuan
            ), "Thứ tự mẫu không nhất quán"

        dosage = {
            sample_id: tinh_dosage(gt)
            for sample_id, gt in genotype.items()
        }

        record_theo_alt[alt] = {
            "VCF_ID": vcf_id,
            "Genotype": genotype,
            "Dosage": dosage
        }

        print("\n--- RECORD VCF ---")

        print("VCF_ID:", vcf_id)

        print("POS:", vi_tri)

        print("REF:", ref)

        print("ALT:", alt)

        print("FILTER:", bo_loc)

        print("Số cá thể:", len(genotype))

        print("\nPhân bố GT gốc:")

        for gt, n in sorted(
            Counter(genotype.values()).items()
        ):

            print(gt, ":", n)

        print("\nPhân bố ALT dosage:")

        thong_ke = Counter(dosage.values())

        for loai in [
            0,
            1,
            2,
            "Thieu_toan_bo",
            "Thieu_mot_allele",
            "Bat_thuong"
        ]:

            print(loai, ":", thong_ke[loai])

        assert sum(thong_ke.values()) == 3202

        so_ca_the_mang_alt = (
            thong_ke[1] + thong_ke[2]
        )

        so_ban_sao_alt = (
            thong_ke[1] + 2 * thong_ke[2]
        )

        so_ca_the_day_du = (
            thong_ke[0]
            + thong_ke[1]
            + thong_ke[2]
        )

        print(
            "Số cá thể có GT đầy đủ mang ALT:",
            so_ca_the_mang_alt
        )

        print(
            "Số bản sao ALT trong GT đầy đủ:",
            so_ban_sao_alt
        )

        if so_ca_the_day_du:

            tan_suat_alt = (
                so_ban_sao_alt
                / (2 * so_ca_the_day_du)
            )

            print(
                "Tần suất ALT trên GT đầy đủ:",
                f"{tan_suat_alt:.8f}"
            )


    # ======================================
    # 6. Đối chiếu hai record theo SampleID
    # ======================================

    record_seldin = record_theo_alt[
        locus["alt_seldin"]
    ]

    record_khac = record_theo_alt[
        locus["alt_khac"]
    ]

    dosage_seldin = record_seldin["Dosage"]

    dosage_khac = record_khac["Dosage"]

    bang_doi_chieu = Counter()

    for sample_id in danh_sach_mau_chuan:

        d1 = dosage_seldin[sample_id]

        d2 = dosage_khac[sample_id]

        bang_doi_chieu[(d1, d2)] += 1

    assert sum(bang_doi_chieu.values()) == 3202

    print("\n=== ĐỐI CHIẾU HAI RECORD ===")

    print("ALT Seldin:", locus["alt_seldin"])

    print("ALT ngoài Seldin:", locus["alt_khac"])

    print(
        "Dosage_Seldin | Dosage_khac | So_ca_the"
    )

    for (d1, d2), n in sorted(
        bang_doi_chieu.items(),
        key=lambda x: (
            str(x[0][0]),
            str(x[0][1])
        )
    ):

        print(d1, "|", d2, "|", n)


    # ======================================
    # 7. Kiểm tra cá thể mang ALT ngoài panel
    # ======================================

    cac_mau_mang_alt_khac = [
        sample_id
        for sample_id in danh_sach_mau_chuan
        if dosage_khac[sample_id] in {1, 2}
    ]

    print("\n=== ALT NGOÀI PANEL SELDIN ===")

    print(
        "Số cá thể có GT đầy đủ mang ALT khác:",
        len(cac_mau_mang_alt_khac)
    )

    print(
        "Phân bố dosage Seldin của các cá thể này:"
    )

    thong_ke_mau = Counter(
        dosage_seldin[sample_id]
        for sample_id in cac_mau_mang_alt_khac
    )

    for loai, n in thong_ke_mau.items():

        print(loai, ":", n)

    # Kiểm tra tổng dosage của hai record

    so_mau_tong_dosage_lon_hon_2 = sum(
        isinstance(dosage_seldin[s], int)
        and isinstance(dosage_khac[s], int)
        and (
            dosage_seldin[s]
            + dosage_khac[s] > 2
        )
        for s in danh_sach_mau_chuan
    )

    print(
        "Số cá thể có tổng hai dosage > 2:",
        so_mau_tong_dosage_lon_hon_2
    )
# ======================================
    # 8. Kiểm tra phased genotype
    # ======================================

    print("\n=== KIỂM TRA PHASED GENOTYPE ===")

    thong_ke_phase = Counter()

    for sample_id in cac_mau_mang_alt_khac:

        gt_seldin = record_seldin["Genotype"][sample_id]

        gt_khac = record_khac["Genotype"][sample_id]

        print(
            "GT Seldin:", gt_seldin,
            "| GT ngoài panel:", gt_khac
        )

        if dosage_seldin[sample_id] == 0:

            thong_ke_phase["Chi_mang_ALT_khac"] += 1

            continue

        if "|" not in gt_seldin or "|" not in gt_khac:

            thong_ke_phase["Khong_co_phase"] += 1

            continue

        allele_seldin = gt_seldin.split("|")

        allele_khac = gt_khac.split("|")

        cung_haplotype = any(
            a == "1" and b == "1"
            for a, b in zip(
                allele_seldin,
                allele_khac
            )
        )

        if cung_haplotype:

            thong_ke_phase["Cung_haplotype"] += 1

        else:

            thong_ke_phase["Khac_haplotype"] += 1

    print("\nTổng hợp phased genotype:")

    for loai, n in sorted(
        thong_ke_phase.items()
    ):

        print(loai, ":", n)

    assert sum(thong_ke_phase.values()) == len(
        cac_mau_mang_alt_khac
    )

print("\n" + "=" * 60)

print("HOÀN THÀNH KIỂM CHỨNG HAI LOCUS.")

print("Không thay đổi genotype hoặc dữ liệu nguồn.")

print("Chưa quyết định cách mã hóa cuối cùng.")


    
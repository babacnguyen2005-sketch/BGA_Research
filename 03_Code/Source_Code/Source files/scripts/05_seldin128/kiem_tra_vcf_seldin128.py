
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import re
import subprocess

import xlrd


# ==========================================
# 1. Xác định thư mục gốc và hàm hỗ trợ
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


def ghi_csv(duong_dan, cot, du_lieu):

    with duong_dan.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=cot
        )

        writer.writeheader()

        writer.writerows(du_lieu)


# ==========================================
# 2. Hàm phân loại record VCF
# ==========================================

bo_sung = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C"
}


def phan_loai_record(a, b, ref, alt, ref_ensembl):

    tap_nguon = {a, b}

    tap_bo_sung = {
        bo_sung[x] for x in tap_nguon
    }

    # Không tự động tách multiallelic

    if "," in alt:

        return "Multiallelic", False

    # Kiểm tra SNP biallelic ACGT

    if (
        ref not in bo_sung
        or alt not in bo_sung
        or ref == alt
    ):

        return "Khong_phai_SNP_biallelic_ACGT", False

    tap_vcf = {ref, alt}

    # Phân loại mức độ tương thích allele

    if tap_vcf == tap_nguon and tap_vcf == tap_bo_sung:

        loai = "Palindromic"

    elif tap_vcf == tap_nguon:

        loai = "Khop_truc_tiep"

    elif tap_vcf == tap_bo_sung:

        loai = "Khop_sau_bo_sung"

    else:

        return "Khong_khop_allele", False

    return loai, ref == ref_ensembl


def main():

    thu_muc_goc = tim_thu_muc_goc()

    thu_muc_panel = (
        thu_muc_goc / "data/processed/panels"
    )

    thu_muc_raw = (
        thu_muc_goc / "data/raw"
    )

    bcftools = Path(
        r"C:\msys64\ucrt64\bin\bcftools.exe"
    )

    assert bcftools.is_file(), (
        f"Thiếu bcftools: {bcftools}"
    )

    # ======================================
    # 3. Đọc rsID và allele từ phụ lục S2
    # ======================================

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

    assert (
        sheet.cell_value(3, 0).strip()
        == "Site name"
    )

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

    # ======================================
    # 4. Lấy tọa độ GRCh38 theo rsID
    # ======================================

    toa_do = doc_csv(
        thu_muc_panel
        / "panel_grch38_positions.csv"
    )

    assert len(toa_do) == len({
        d["rsid"] for d in toa_do
    })

    theo_rsid = {
        d["rsid"]: d
        for d in toa_do
    }

    ensembl = json.loads(

        (thu_muc_panel / "ensembl_raw.json")

        .read_text(encoding="utf-8-sig")
    )

    theo_nst = defaultdict(list)

    thong_tin = {}

    theo_locus = {}

    for rsid, (a, b) in nguon.items():

        dong = theo_rsid[rsid]

        nst = dong["grch38_chrom"]

        pos = int(dong["grch38_pos"])

        assert nst in {
            str(i) for i in range(1, 23)
        }

        assert pos > 0

        assert dong["mapped"] == "True"

        cac_mapping = [

            m for m in ensembl[rsid]["mappings"]

            if m.get("assembly_name") == "GRCh38"

            and m.get("coord_system") == "chromosome"

            and str(m.get("seq_region_name"))
            in {str(i) for i in range(1, 23)}
        ]

        assert len(cac_mapping) == 1, rsid

        m = cac_mapping[0]

        assert str(m["seq_region_name"]) == nst, rsid

        assert (
            m["start"] == m["end"] == pos
            and m["strand"] == 1
        ), rsid

        assert ensembl[rsid]["var_class"] == "SNP"

        allele_ensembl = m["allele_string"]

        assert (
            allele_ensembl
            == dong["ensembl_alleles"]
        ), rsid

        ref_ensembl = allele_ensembl.split("/")[0]

        assert set(
            allele_ensembl.split("/")
        ).issubset(bo_sung), rsid

        chrom = f"chr{nst}"

        locus = (chrom, pos)

        assert locus not in theo_locus, locus

        theo_locus[locus] = rsid

        theo_nst[nst].append(pos)

        thong_tin[rsid] = {

            "rsid": rsid,

            "CHROM": chrom,

            "POS": pos,

            "Seldin_allele1": a,

            "Seldin_allele2": b,

            "Ensembl_alleles": allele_ensembl,

            "Ensembl_REF": ref_ensembl
        }

    assert len(theo_locus) == 128

    assert len(theo_nst) == 22

    # ======================================
    # 5. Truy vấn VCF theo từng NST
    # ======================================

    record_theo_rsid = defaultdict(list)

    for nst in sorted(theo_nst, key=int):

        vcf = thu_muc_raw / (

            f"1kGP_high_coverage_Illumina.chr{nst}."

            "filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
        )

        assert vcf.is_file(), (
            f"Thiếu VCF: {vcf}"
        )

        assert Path(str(vcf) + ".tbi").is_file(), (
            f"Thiếu index: {vcf}"
        )

        vi_tri = sorted(theo_nst[nst])

        vung = ",".join(
            f"chr{nst}:{p}-{p}"
            for p in vi_tri
        )

        lenh = [

            str(bcftools),

            "query",

            "-r", vung,

            "--regions-overlap", "0",

            "-f",
            r"%CHROM\t%POS\t%ID\t%REF\t%ALT\n",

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

                f"bcftools lỗi tại NST {nst}: "
                f"{ket_qua.returncode}"
            )

        so_record = 0

        for dong in ket_qua.stdout.splitlines():

            chrom, pos, vcf_id, ref, alt = (
                dong.split("\t")
            )

            locus = (chrom, int(pos))

            assert locus in theo_locus, (
                f"Record ngoài vị trí yêu cầu: {locus}"
            )

            rsid = theo_locus[locus]

            a, b = nguon[rsid]

            tt = thong_tin[rsid]

            loai, ung_vien = phan_loai_record(

                a,

                b,

                ref,

                alt,

                tt["Ensembl_REF"]
            )

            record_theo_rsid[rsid].append({

                **tt,

                "VCF_ID": vcf_id,

                "REF": ref,

                "ALT": alt,

                "REF_khop_Ensembl":
                    ref == tt["Ensembl_REF"],

                "rsID_khop":
                    rsid in vcf_id.split(";"),

                "Phan_loai": loai,

                "Ung_vien_biallelic": ung_vien
            })

            so_record += 1

        print(
            f"NST {nst}: "
            f"{len(vi_tri)} locus yêu cầu, "
            f"{so_record} record VCF"
        )

    # ======================================
    # 6. Tổng hợp kết quả theo từng rsID
    # ======================================

    chi_tiet = []

    tong_hop = []

    for rsid, tt in thong_tin.items():

        records = record_theo_rsid[rsid]

        chi_tiet.extend(records)

        so_ung_vien = sum(
            d["Ung_vien_biallelic"]
            for d in records
        )

        so_multi = sum(
            "," in d["ALT"]
            for d in records
        )

        if not records:

            ket_luan = "Khong_co_record"

        elif len(records) == 1 and so_ung_vien == 1:

            ket_luan = "Dat"

        else:

            ket_luan = "Can_kiem_tra"

        tong_hop.append({

            "rsid": rsid,

            "CHROM": tt["CHROM"],

            "POS": tt["POS"],

            "So_record_VCF": len(records),

            "So_ung_vien_biallelic": so_ung_vien,

            "So_record_multiallelic": so_multi,

            "Ket_luan": ket_luan
        })

    # ======================================
    # 7. Lưu báo cáo kiểm chứng
    # ======================================

    cot_chi_tiet = [

        "rsid",

        "CHROM",

        "POS",

        "Seldin_allele1",

        "Seldin_allele2",

        "Ensembl_alleles",

        "Ensembl_REF",

        "VCF_ID",

        "REF",

        "ALT",

        "REF_khop_Ensembl",

        "rsID_khop",

        "Phan_loai",

        "Ung_vien_biallelic"
    ]

    cot_tong_hop = [

        "rsid",

        "CHROM",

        "POS",

        "So_record_VCF",

        "So_ung_vien_biallelic",

        "So_record_multiallelic",

        "Ket_luan"
    ]

    file_chi_tiet = (

        thu_muc_panel

        / "kiem_tra_vcf_seldin128_chi_tiet.csv"
    )

    file_tong_hop = (

        thu_muc_panel

        / "kiem_tra_vcf_seldin128_tong_hop.csv"
    )

    ghi_csv(
        file_chi_tiet,
        cot_chi_tiet,
        chi_tiet
    )

    ghi_csv(
        file_tong_hop,
        cot_tong_hop,
        tong_hop
    )

    # ======================================
    # 8. Hiển thị kết quả
    # ======================================

    print("\n=== TỔNG HỢP KIỂM CHỨNG VCF ===")

    print("Tổng locus yêu cầu:", len(tong_hop))

    print("Tổng record VCF:", len(chi_tiet))

    print(
        "Số locus không có record:",
        sum(
            d["So_record_VCF"] == 0
            for d in tong_hop
        )
    )

    print(
        "Số locus có nhiều record:",
        sum(
            d["So_record_VCF"] > 1
            for d in tong_hop
        )
    )

    print(
        "Số record multiallelic:",
        sum(
            d["So_record_multiallelic"]
            for d in tong_hop
        )
    )

    print(
        "Số locus có đúng một ứng viên:",
        sum(
            d["So_ung_vien_biallelic"] == 1
            for d in tong_hop
        )
    )

    print(
        "Số record REF khớp Ensembl:",
        sum(
            d["REF_khop_Ensembl"]
            for d in chi_tiet
        )
    )

    print(
        "Số record rsID khớp:",
        sum(
            d["rsID_khop"]
            for d in chi_tiet
        )
    )

    print("\nPhân loại tất cả record:")

    for ten, n in sorted(

        Counter(
            d["Phan_loai"] for d in chi_tiet
        ).items()
    ):

        print(ten, ":", n)

    print("\nKết luận theo locus:")

    for ten, n in sorted(

        Counter(
            d["Ket_luan"] for d in tong_hop
        ).items()
    ):

        print(ten, ":", n)

    for d in tong_hop:

        if d["Ket_luan"] != "Dat":

            print("Cần xem xét:", d)

    print("\nFile chi tiết:", file_chi_tiet)

    print("File tổng hợp:", file_tong_hop)

    print("Không sửa VCF, index hay manifest nguồn.")

    print("Chưa đọc genotype hoặc đánh giá missingness/MAF.")


if __name__ == "__main__":

    main()

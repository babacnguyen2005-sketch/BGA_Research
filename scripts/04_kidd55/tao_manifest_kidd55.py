
from pathlib import Path
from collections import Counter
import csv
import re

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

thu_muc_nguon = thu_muc_goc / "configs/panels"

thu_muc_panel = thu_muc_goc / "data/processed/panels"


# ==========================================
# 2. Hàm đọc CSV
# ==========================================

def doc_csv(duong_dan):

    with duong_dan.open(encoding="utf-8-sig") as file:

        return list(csv.DictReader(file))


# ==========================================
# 3. Đọc thông tin từ file Kidd gốc
# ==========================================

thong_tin_goc = {}

file_nguon = (
    thu_muc_nguon / "KiddLab55_alleleF (1).txt"
)

with file_nguon.open(encoding="utf-8-sig") as file:

    for dong in file:

        dong = dong.strip()

        if re.match(r"^rs[0-9]+\s*\|", dong):

            rsid, nst, gene = [
                x.strip() for x in dong.split("|", 2)
            ]

            tieu_de = next(file).strip().split()

            assert len(tieu_de) == 4
            assert tieu_de[:2] == ["popName", "#chrom"]

            a, b = tieu_de[-2:]

            assert a != b
            assert a in {"A", "C", "G", "T"}
            assert b in {"A", "C", "G", "T"}
            assert rsid not in thong_tin_goc

            thong_tin_goc[rsid] = {

                "STT": len(thong_tin_goc) + 1,

                "NST": nst,

                "Gene": gene,

                "Allele1": a,

                "Allele2": b
            }

assert len(thong_tin_goc) == 55


# ==========================================
# 4. Đọc kết quả kiểm chứng VCF
# ==========================================

chi_tiet = doc_csv(
    thu_muc_panel
    / "kiem_tra_vcf_kidd55_chi_tiet.csv"
)

tong_hop = doc_csv(
    thu_muc_panel
    / "kiem_tra_vcf_kidd55_tong_hop.csv"
)

toa_do = [

    dong for dong in doc_csv(
        thu_muc_panel / "panel_grch38_positions.csv"
    )

    if dong["panel"] == "Kidd55"
]

assert len(chi_tiet) == 55
assert len(tong_hop) == 55
assert len(toa_do) == 55

chi_tiet_theo_rsid = {
    dong["rsid"]: dong for dong in chi_tiet
}

tong_hop_theo_rsid = {
    dong["rsid"]: dong for dong in tong_hop
}

toa_do_theo_rsid = {
    dong["rsid"]: dong for dong in toa_do
}

assert (
    set(thong_tin_goc)
    == set(chi_tiet_theo_rsid)
    == set(tong_hop_theo_rsid)
    == set(toa_do_theo_rsid)
)

print("=== KIỂM TRA ĐẦU VÀO ===")

print("Số SNP nguồn Kidd:", len(thong_tin_goc))
print("Số record VCF:", len(chi_tiet))
print("Số locus tổng hợp:", len(tong_hop))


# ==========================================
# 5. Tạo manifest
# ==========================================

manifest = []

thong_ke = Counter()

bo_sung = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C"
}

for rsid, goc in thong_tin_goc.items():

    vcf = chi_tiet_theo_rsid[rsid]

    tong = tong_hop_theo_rsid[rsid]

    mapping = toa_do_theo_rsid[rsid]

    # Kiểm tra locus có đúng một ứng viên

    assert int(tong["So_record_VCF"]) == 1

    assert int(tong["So_ung_vien_biallelic"]) == 1

    assert tong["Ket_luan"] == "Mot_ung_vien_biallelic"

    assert vcf["Ung_vien_biallelic"] == "True"

    assert vcf["REF_khop_Ensembl"] == "True"

    # Kiểm tra tọa độ

    chrom = vcf["CHROM"]

    pos = int(vcf["POS"])

    assert chrom == "chr" + goc["NST"]

    assert chrom == "chr" + mapping["grch38_chrom"]

    assert pos == int(mapping["grch38_pos"])

    assert pos == int(tong["POS"])

    assert chrom == tong["CHROM"]

    # Kiểm tra allele

    ref = vcf["REF"]

    alt = vcf["ALT"]

    a = goc["Allele1"]

    b = goc["Allele2"]

    assert a == vcf["Kidd_allele1"]
    assert b == vcf["Kidd_allele2"]

    assert ref in bo_sung
    assert alt in bo_sung
    assert ref != alt

    assert {ref, alt} == {a, b}

    assert ref == vcf["Ensembl_REF"]

    assert (
        vcf["Ensembl_alleles"]
        == mapping["ensembl_alleles"]
    )

    assert ref == mapping["ensembl_alleles"].split("/")[0]

    # Kiểm tra ID của record VCF

    id_ky_vong = (
        f"{goc['NST']}:{pos}:{ref}:{alt}"
    )

    assert vcf["VCF_ID"] == id_ky_vong

    # Phân loại SNP đối xứng

    palindromic = (
        {a, b} == {bo_sung[a], bo_sung[b]}
    )

    if palindromic:

        assert vcf["Phan_loai"] == "Biallelic_doi_xung"

        huong_allele = "Chua_xac_dinh"

        thong_ke["Palindromic"] += 1

    else:

        assert (
            vcf["Phan_loai"]
            == "Biallelic_khop_truc_tiep"
        )

        huong_allele = "Phu_hop_mach_thuan"

        thong_ke["Non_palindromic"] += 1

    # Thống kê quan hệ theo ký tự allele

    if a == ref:

        thong_ke["Kidd_allele1_trung_REF"] += 1

    elif a == alt:

        thong_ke["Kidd_allele1_trung_ALT"] += 1

    # Tạo bản ghi manifest

    ban_ghi = {

        "Panel": "Kidd55",

        "STT": goc["STT"],

        "rsid": rsid,

        "Gene_nguon": goc["Gene"],

        "GenomeBuild": "GRCh38",

        "CHROM": chrom,

        "POS": pos,

        "REF": ref,

        "ALT": alt,

        "VCF_ID": vcf["VCF_ID"],

        "Kidd_allele1": a,

        "Kidd_allele2": b,

        "Ensembl_alleles": vcf["Ensembl_alleles"],

        "Palindromic": palindromic,

        "Huong_allele_Kidd": huong_allele,

        "Allele_ma_hoa": alt,

        "Phuong_phap_ma_hoa": "ALT_dosage",

        "Trang_thai_mapping": "DAT"
    }

    manifest.append(ban_ghi)


# ==========================================
# 6. Kiểm chứng manifest
# ==========================================

assert len(manifest) == 55

assert len({
    dong["rsid"] for dong in manifest
}) == 55

assert len({
    dong["VCF_ID"] for dong in manifest
}) == 55

assert len({
    (dong["CHROM"], dong["POS"])
    for dong in manifest
}) == 55

assert len({
    dong["CHROM"] for dong in manifest
}) == 21

assert thong_ke["Palindromic"] == 4

assert thong_ke["Non_palindromic"] == 51

assert thong_ke["Kidd_allele1_trung_REF"] == 30

assert thong_ke["Kidd_allele1_trung_ALT"] == 25

assert all(
    dong["Allele_ma_hoa"] == dong["ALT"]
    for dong in manifest
)


# ==========================================
# 7. Thống kê kết quả
# ==========================================

print("\n=== KẾT QUẢ MANIFEST KIDD-55 ===")

print("Tổng SNP:", len(manifest))

print("Số locus duy nhất: 55")

print("Số NST chứa SNP: 21")

for ten, so_luong in sorted(thong_ke.items()):

    print(f"{ten}: {so_luong}")

print("\n=== SNP CHƯA XÁC ĐỊNH HƯỚNG KIDD ===")

for dong in manifest:

    if dong["Palindromic"]:

        print(
            dong["rsid"],
            dong["CHROM"],
            dong["POS"],
            dong["REF"],
            dong["ALT"]
        )


# ==========================================
# 8. Lưu manifest chính thức
# ==========================================

file_manifest = (
    thu_muc_panel / "manifest_kidd55_chinh_thuc.csv"
)

with file_manifest.open(
    "w", newline="", encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(manifest[0].keys())
    )

    writer.writeheader()

    writer.writerows(manifest)

# Đọc lại file để kiểm chứng đầu ra

manifest_da_luu = doc_csv(file_manifest)

assert len(manifest_da_luu) == 55

assert manifest_da_luu == [

    {
        cot: str(gia_tri)
        for cot, gia_tri in dong.items()
    }

    for dong in manifest
]

print("\nĐã lưu:", file_manifest)

print("KIỂM TRA: ĐẠT")

print("HOÀN THÀNH MANIFEST KIDD-55.")

print("Chưa trích xuất genotype.")

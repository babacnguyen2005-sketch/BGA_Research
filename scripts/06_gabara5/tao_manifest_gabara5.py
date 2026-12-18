
from pathlib import Path
import csv


# ==========================================
# 1. Xác định thư mục gốc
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


thu_muc_goc = tim_thu_muc_goc()

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Danh sách 5 SNP từ repository tham khảo
# ==========================================

danh_sach_snp = [
    ("rs2814778", "chr1"),
    ("rs3827760", "chr2"),
    ("rs1426654", "chr15"),
    ("rs16891982", "chr5"),
    ("rs12913832", "chr15")
]

assert len(danh_sach_snp) == 5

assert len({
    rsid for rsid, nst in danh_sach_snp
}) == 5


# ==========================================
# 3. Đọc manifest Kidd-55 chính thức
# ==========================================

file_kidd = (
    thu_muc_panel / "manifest_kidd55_chinh_thuc.csv"
)

with file_kidd.open(
    encoding="utf-8-sig",
    newline=""
) as file:

    kidd = list(csv.DictReader(file))

assert len(kidd) == 55

kidd_theo_rsid = {
    dong["rsid"]: dong
    for dong in kidd
}

assert len(kidd_theo_rsid) == 55


# ==========================================
# 4. Kế thừa mapping của 5 SNP
# ==========================================

manifest = []

print("=== KIỂM CHỨNG PANEL GABARA-5 ===")

for stt, (rsid, nst) in enumerate(
    danh_sach_snp, start=1
):

    assert rsid in kidd_theo_rsid, rsid

    dong_kidd = kidd_theo_rsid[rsid]

    assert dong_kidd["CHROM"] == nst, rsid

    assert dong_kidd["GenomeBuild"] == "GRCh38"

    assert int(dong_kidd["POS"]) > 0

    ref = dong_kidd["REF"]

    alt = dong_kidd["ALT"]

    assert ref in {"A", "C", "G", "T"}

    assert alt in {"A", "C", "G", "T"}

    assert ref != alt

    assert dong_kidd["Allele_ma_hoa"] == alt

    assert (
        dong_kidd["Phuong_phap_ma_hoa"]
        == "ALT_dosage"
    )

    # Sao chép bản ghi để không sửa manifest Kidd

    dong_moi = dong_kidd.copy()

    dong_moi["Panel"] = "Gabara5"

    dong_moi["STT"] = stt

    dong_moi["STT_Kidd55"] = dong_kidd["STT"]

    dong_moi["Nguon_danh_sach"] = (
        "forensic-ancestry-benchmark"
    )

    dong_moi["Nguon_mapping"] = (
        "manifest_kidd55_chinh_thuc.csv"
    )

    dong_moi["Quy_tac_missing"] = "GT_khong_day_du"

    manifest.append(dong_moi)

    print(
        rsid,
        f'{dong_moi["CHROM"]}:{dong_moi["POS"]}',
        f"REF/ALT: {ref}/{alt}",
        "| Allele mã hóa:", alt,
        "| Palindromic:", dong_moi["Palindromic"]
    )


# ==========================================
# 5. Kiểm chứng manifest cuối cùng
# ==========================================

assert len(manifest) == 5

assert len({
    d["rsid"] for d in manifest
}) == 5

assert len({
    (d["CHROM"], int(d["POS"]))
    for d in manifest
}) == 5

assert len({
    d["VCF_ID"] for d in manifest
}) == 5

assert len({
    d["CHROM"] for d in manifest
}) == 4

assert [
    d["rsid"] for d in manifest
] == [
    rsid for rsid, nst in danh_sach_snp
]

snp_palindromic = [
    d["rsid"]
    for d in manifest
    if {d["REF"], d["ALT"]} in [
        {"A", "T"}, {"C", "G"}
    ]
]

assert snp_palindromic == ["rs16891982"]


# ==========================================
# 6. Lưu manifest chính thức
# ==========================================

file_dau_ra = (
    thu_muc_panel / "manifest_gabara5_chinh_thuc.csv"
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
# 7. Tổng hợp kết quả
# ==========================================

print("\n=== MANIFEST GABARA-5 CHÍNH THỨC ===")

print("Tổng số SNP:", len(manifest))

print("Số SNP thuộc Kidd-55:", len(manifest))

print("Số NST:", len({
    d["CHROM"] for d in manifest
}))

print("Số Palindromic SNP:", len(snp_palindromic))

print("Palindromic SNP:", snp_palindromic)

print("Phương pháp mã hóa: ALT dosage")

print("Số SNP cần mapping bổ sung: 0")

print("Số cá thể dự kiến: 3202")

print("Kích thước ma trận dự kiến: 3202 x 5")

print("Tổng số ô genotype dự kiến:", 3202 * 5)

print("\nFile đầu ra:", file_dau_ra)

print("TẠO MANIFEST GABARA-5: THÀNH CÔNG")

print("Không thay đổi manifest Kidd-55.")

print("Chưa trích xuất genotype.")

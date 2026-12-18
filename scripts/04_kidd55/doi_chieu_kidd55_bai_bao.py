from pathlib import Path
import re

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

file_allele = (
    thu_muc_goc
    / "configs/panels/KiddLab55_alleleF (1).txt"
)

# Danh sách phiên âm từ Table 1, Kidd et al. (2014)
# DOI: 10.1016/j.fsigen.2014.01.002

danh_sach_bai_bao = """
rs3737576 rs7554936 rs2814778
rs798443 rs1876482 rs1834619 rs3827760
rs260690 rs6754311 rs10497191
rs12498138
rs4833103 rs1229984 rs3811801 rs7657799
rs16891982 rs7722456 rs870347
rs3823159 rs192655
rs917115 rs1462906 rs6990312 rs2196051 rs1871534
rs3814134
rs4918664
rs174570 rs1079597
rs2238151 rs671
rs7997709 rs1572018 rs2166624 rs7326934 rs9522149
rs200354
rs1800414 rs12913832 rs12439433 rs735480 rs1426654
rs459920
rs4411548 rs2593595 rs17642714 rs4471745 rs11652805
rs2042762 rs7226659 rs3916235 rs4891825
rs7251928
rs310644
rs2024566
""".split()

rsid_bai_bao = set(danh_sach_bai_bao)

# Đọc danh sách rsID từ file hiện có

noi_dung = file_allele.read_text(
    encoding="utf-8-sig"
)

rsid_file = set(
    re.findall(
        r"^\s*(rs[0-9]+)\s*\|",
        noi_dung,
        flags=re.MULTILINE
    )
)

# Đối chiếu hai danh sách

giao = rsid_bai_bao & rsid_file

print("=== ĐỐI CHIẾU KIDD-55 VỚI BÀI BÁO ===")

print("Số SNP bài báo:", len(rsid_bai_bao))

print("Số SNP file nguồn:", len(rsid_file))

print("Số SNP trùng khớp:", len(giao))

print(
    "SNP chỉ có trong bài báo:",
    sorted(rsid_bai_bao - rsid_file)
)

print(
    "SNP chỉ có trong file nguồn:",
    sorted(rsid_file - rsid_bai_bao)
)

assert len(danh_sach_bai_bao) == 55
assert len(rsid_bai_bao) == 55
assert len(rsid_file) == 55
assert rsid_bai_bao == rsid_file

print("\nKIỂM TRA: ĐẠT")

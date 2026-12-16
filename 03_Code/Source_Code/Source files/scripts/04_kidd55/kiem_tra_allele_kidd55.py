from pathlib import Path
from collections import defaultdict
import re

# 1. Khai báo đường dẫn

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
thu_muc_panel = thu_muc_goc / "configs/panels"

file_allele = thu_muc_panel / "KiddLab55_alleleF (1).txt"

file_genotype = thu_muc_panel / "55KiddLabAI_New (1).txt"

# 2. Đọc allele của từng SNP

thong_tin_snp = {}

with file_allele.open(encoding="utf-8-sig") as file:

    for dong in file:

        dong = dong.strip()

        if re.match(r"^rs[0-9]+\s*\|", dong):

            rsid, nst, gene = [
                x.strip() for x in dong.split("|", 2)
            ]

            tieu_de = next(file).strip().split()

            if (
                len(tieu_de) != 4
                or tieu_de[:2] != ["popName", "#chrom"]
            ):
                raise ValueError(
                    f"Tiêu đề không hợp lệ: {rsid}, {tieu_de}"
                )

            allele_1, allele_2 = tieu_de[-2:]

            assert allele_1 in "ACGT" and len(allele_1) == 1
            assert allele_2 in "ACGT" and len(allele_2) == 1
            assert allele_1 != allele_2
            assert rsid not in thong_tin_snp

            thong_tin_snp[rsid] = {
                "NST": nst,
                "Gene": gene,
                "Allele_1": allele_1,
                "Allele_2": allele_2
            }

# 3. Đọc các genotype được ghi nhận

genotype_theo_snp = defaultdict(set)

with file_genotype.open(encoding="utf-8-sig") as file:

    next(file)

    for dong in file:

        if not dong.strip():
            continue

        _, rsid, genotype, tan_suat = (
            dong.strip().rsplit(maxsplit=3)
        )

        # Chuẩn hóa CT và TC thành cùng một genotype
        genotype = "".join(sorted(genotype.upper()))

        genotype_theo_snp[rsid].add(genotype)

# 4. Đối chiếu allele và genotype

snp_khop = []
snp_khong_khop = []
snp_doi_xung = []

print("=== KIỂM TRA ALLELE KIDD-55 ===")

for rsid, thong_tin in sorted(thong_tin_snp.items()):

    a = thong_tin["Allele_1"]
    b = thong_tin["Allele_2"]

    genotype_ky_vong = {
        a + a,
        "".join(sorted(a + b)),
        b + b
    }

    genotype_thuc_te = genotype_theo_snp[rsid]

    khop = genotype_ky_vong == genotype_thuc_te

    if khop:
        snp_khop.append(rsid)
    else:
        snp_khong_khop.append(rsid)

    # Kiểm tra SNP đối xứng khi đảo mạch
    doi_xung = {a, b} in [{"A", "T"}, {"C", "G"}]

    if doi_xung:
        snp_doi_xung.append(rsid)

    print(
        rsid,
        "NST:", thong_tin["NST"],
        "Allele:", a + "/" + b,
        "Genotype:", ",".join(sorted(genotype_thuc_te)),
        "Khớp:", khop,
        "Đối xứng:", doi_xung
    )

# 5. Tổng hợp kết quả

print("\n=== TỔNG HỢP ===")

print("Tổng SNP:", len(thong_tin_snp))
print("SNP khớp allele và genotype:", len(snp_khop))
print("SNP không khớp:", len(snp_khong_khop))
print("Danh sách không khớp:", snp_khong_khop)

print("\nSố SNP đối xứng:", len(snp_doi_xung))
print("Danh sách SNP đối xứng:", snp_doi_xung)

# 6. Kiểm chứng cuối cùng

assert len(thong_tin_snp) == 55
assert set(thong_tin_snp) == set(genotype_theo_snp)
assert len(snp_khop) == 55

print("\nKIỂM TRA: ĐẠT")
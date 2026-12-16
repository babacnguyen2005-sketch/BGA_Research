
from pathlib import Path
from collections import Counter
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

thu_muc_panel = thu_muc_goc / "configs/panels"

file_genotype_cu = (
    thu_muc_panel / "55KiddLabAI_.txt"
)

file_genotype_moi = (
    thu_muc_panel / "55KiddLabAI_New (1).txt"
)

file_allele = (
    thu_muc_panel / "KiddLab55_alleleF (1).txt"
)


# ==========================================
# 2. Đọc rsID từ file Genotype Frequency
# ==========================================

def doc_rsid_genotype(duong_dan):

    danh_sach_rsid = set()

    so_dong = 0

    with duong_dan.open(
        encoding="utf-8-sig"
    ) as file:

        tieu_de = file.readline().split()

        assert "RS_NUMBER" in tieu_de

        for dong in file:

            if not dong.strip():
                continue

            ket_qua = re.findall(
                r"\brs[0-9]+\b",
                dong
            )

            if len(ket_qua) != 1:
                raise ValueError(
                    f"Dòng không hợp lệ: {dong}"
                )

            danh_sach_rsid.add(ket_qua[0])

            so_dong += 1

    print("\nTên file:", duong_dan.name)

    print("Số dòng dữ liệu:", so_dong)

    print("Số rsID duy nhất:", len(danh_sach_rsid))

    return danh_sach_rsid


# ==========================================
# 3. Đọc thông tin từ file Allele Frequency
# ==========================================

def doc_rsid_allele(duong_dan):

    thong_tin_snp = {}

    with duong_dan.open(
        encoding="utf-8-sig"
    ) as file:

        for dong in file:

            dong = dong.strip()

            # Chỉ đọc dòng tiêu đề của mỗi SNP
            if re.match(r"^rs[0-9]+\s*\|", dong):

                cac_phan = [
                    x.strip()
                    for x in dong.split("|", 2)
                ]

                if len(cac_phan) != 3:
                    raise ValueError(dong)

                rsid, nst, gene = cac_phan

                assert rsid not in thong_tin_snp

                thong_tin_snp[rsid] = {
                    "NST": nst,
                    "Gene": gene
                }

    print("\nTên file:", duong_dan.name)

    print("Số rsID duy nhất:", len(thong_tin_snp))

    return thong_tin_snp


# ==========================================
# 4. Đọc cả ba file
# ==========================================

print("=== KIỂM TRA PANEL KIDD-55 ===")

rsid_cu = doc_rsid_genotype(file_genotype_cu)

rsid_moi = doc_rsid_genotype(file_genotype_moi)

thong_tin_snp = doc_rsid_allele(file_allele)

rsid_allele = set(thong_tin_snp)


# ==========================================
# 5. Đối chiếu ba tập hợp rsID
# ==========================================

giao = rsid_cu & rsid_moi & rsid_allele

hop = rsid_cu | rsid_moi | rsid_allele

print("\n=== ĐỐI CHIẾU RSID ===")

print("Số SNP chung cả ba file:", len(giao))

print("Tổng SNP duy nhất:", len(hop))

print("SNP thiếu trong file cũ:", sorted(hop - rsid_cu))

print("SNP thiếu trong file mới:", sorted(hop - rsid_moi))

print("SNP thiếu trong file allele:", sorted(hop - rsid_allele))

print(
    "Ba danh sách giống nhau:",
    rsid_cu == rsid_moi == rsid_allele
)


# ==========================================
# 6. Thống kê theo nhiễm sắc thể
# ==========================================

thong_ke_nst = Counter(
    x["NST"]
    for x in thong_tin_snp.values()
)

print("\n=== PHÂN BỐ SNP THEO NST ===")

for nst, so_snp in sorted(
    thong_ke_nst.items()
):

    print(f"NST {nst}: {so_snp} SNP")

print("Số NST chứa SNP:", len(thong_ke_nst))


# ==========================================
# 7. In danh sách SNP
# ==========================================

print("\n=== DANH SÁCH SNP KIDD-55 ===")

for stt, rsid in enumerate(
    sorted(rsid_allele),
    start=1
):

    nst = thong_tin_snp[rsid]["NST"]

    gene = thong_tin_snp[rsid]["Gene"]

    print(stt, rsid, nst, gene)


# ==========================================
# 8. Kiểm chứng cuối cùng
# ==========================================

assert len(rsid_cu) == 55

assert len(rsid_moi) == 55

assert len(rsid_allele) == 55

assert rsid_cu == rsid_moi == rsid_allele

assert sum(thong_ke_nst.values()) == 55

print("\nKIỂM TRA: ĐẠT")

print("Ba file chứa cùng danh sách 55 SNP.")

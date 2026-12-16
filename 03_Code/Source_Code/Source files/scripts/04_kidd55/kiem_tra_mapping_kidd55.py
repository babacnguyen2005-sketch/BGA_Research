
from pathlib import Path
from collections import Counter
import csv
import json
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
# 2. Đọc danh sách SNP từ file Kidd gốc
# ==========================================

thong_tin_goc = {}

file_nguon = thu_muc_nguon / "KiddLab55_alleleF (1).txt"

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

            allele1, allele2 = tieu_de[-2:]

            assert rsid not in thong_tin_goc

            thong_tin_goc[rsid] = {
                "NST": nst,
                "Gene": gene,
                "Allele1": allele1,
                "Allele2": allele2
            }

assert len(thong_tin_goc) == 55


# ==========================================
# 3. Đọc dữ liệu Ensembl đã lưu
# ==========================================

file_json = thu_muc_panel / "ensembl_raw.json"

du_lieu_ensembl = json.loads(
    file_json.read_text(encoding="utf-8-sig")
)

assert isinstance(du_lieu_ensembl, dict)

print("=== DỮ LIỆU ENSEMBL ===")

print("Tổng rsID trong JSON:", len(du_lieu_ensembl))

print(
    "Số SNP Kidd có trong JSON:",
    len(set(thong_tin_goc) & set(du_lieu_ensembl))
)


# ==========================================
# 4. Đọc hai file CSV cũ
# ==========================================

def doc_csv(duong_dan):

    with duong_dan.open(encoding="utf-8-sig") as file:

        return list(csv.DictReader(file))


manifest = doc_csv(
    thu_muc_panel / "kidd_55_manifest.csv"
)

toa_do = doc_csv(
    thu_muc_panel / "panel_grch38_positions.csv"
)

toa_do_kidd = [
    dong for dong in toa_do
    if dong["panel"] == "Kidd55"
]

manifest_theo_rsid = {
    dong["rsid"]: dong
    for dong in manifest
}

toa_do_theo_rsid = {
    dong["rsid"]: dong
    for dong in toa_do_kidd
}

assert len(manifest) == 55
assert len(toa_do_kidd) == 55

assert set(manifest_theo_rsid) == set(thong_tin_goc)
assert set(toa_do_theo_rsid) == set(thong_tin_goc)


# ==========================================
# 5. Khởi tạo kiểm chứng
# ==========================================

nst_thuong = {
    str(i) for i in range(1, 23)
}

bo_sung = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C"
}

thong_ke = Counter()

cac_locus = set()

cac_snp_nhieu_allele = []

cac_snp_can_kiem_tra = []

print("\n=== KIỂM CHỨNG TỪNG SNP ===")


# ==========================================
# 6. Kiểm chứng từng SNP Kidd-55
# ==========================================

for rsid, goc in sorted(thong_tin_goc.items()):

    # 6.1. Kiểm tra manifest cũ

    ban_ghi_manifest = manifest_theo_rsid[rsid]

    assert ban_ghi_manifest["chrom"] == goc["NST"]

    assert ban_ghi_manifest["gene"] == goc["Gene"]

    assert ban_ghi_manifest["allele1"] == goc["Allele1"]

    assert ban_ghi_manifest["allele2"] == goc["Allele2"]

    thong_ke["Manifest_khop"] += 1

    # 6.2. Tìm mapping GRCh38

    ban_ghi = du_lieu_ensembl.get(rsid)

    if not ban_ghi:

        cac_snp_can_kiem_tra.append(
            (rsid, "Thiếu dữ liệu Ensembl")
        )

        continue

    cac_mapping = [
        m for m in ban_ghi.get("mappings", [])
        if m.get("assembly_name") == "GRCh38"
        and m.get("coord_system") == "chromosome"
        and str(m.get("seq_region_name")) in nst_thuong
    ]

    if len(cac_mapping) != 1:

        cac_snp_can_kiem_tra.append(
            (rsid, f"Số mapping: {len(cac_mapping)}")
        )

        continue

    mapping = cac_mapping[0]

    nst = str(mapping["seq_region_name"])

    vi_tri = mapping["start"]

    strand = mapping["strand"]

    allele_ensembl = mapping["allele_string"]

    # 6.3. Kiểm tra đây là SNP tại một vị trí

    if (
        vi_tri <= 0
        or mapping["start"] != mapping["end"]
        or ban_ghi.get("var_class") != "SNP"
    ):

        cac_snp_can_kiem_tra.append(
            (rsid, "Không phù hợp cấu trúc SNP")
        )

        continue

    thong_ke["Mapping_GRCh38_hop_le"] += 1

    # 6.4. Kiểm tra nhiễm sắc thể

    if nst == goc["NST"]:

        thong_ke["NST_khop"] += 1

    else:

        cac_snp_can_kiem_tra.append(
            (rsid, "Nhiễm sắc thể không khớp")
        )

    # 6.5. Đối chiếu tọa độ với CSV cũ

    dong_csv = toa_do_theo_rsid[rsid]

    toa_do_khop = (
        dong_csv["grch38_chrom"] == nst
        and dong_csv["grch38_pos"] == str(vi_tri)
    )

    if toa_do_khop:

        thong_ke["Toa_do_CSV_khop"] += 1

    else:

        cac_snp_can_kiem_tra.append(
            (rsid, "Tọa độ CSV không khớp JSON")
        )

    if dong_csv["ensembl_alleles"] == allele_ensembl:

        thong_ke["Allele_CSV_khop_JSON"] += 1

    else:

        cac_snp_can_kiem_tra.append(
            (rsid, "Allele CSV không khớp JSON")
        )

    # 6.6. Kiểm tra locus trùng lặp

    locus = (nst, vi_tri)

    if locus in cac_locus:

        cac_snp_can_kiem_tra.append(
            (rsid, "Trùng locus với SNP khác")
        )

    cac_locus.add(locus)

    # 6.7. Kiểm tra allele

    tap_kidd = {
        goc["Allele1"],
        goc["Allele2"]
    }

    tap_ensembl = set(
        allele_ensembl.split("/")
    )

    tap_kidd_bo_sung = {
        bo_sung[a] for a in tap_kidd
    }

    doi_xung = (
        tap_kidd == tap_kidd_bo_sung
    )

    if len(tap_ensembl) > 2:

        cac_snp_nhieu_allele.append(
            (rsid, allele_ensembl)
        )

    if strand != 1:

        trang_thai = "Can_kiem_tra_mapping_strand"

    elif not tap_ensembl.issubset(set("ACGT")):

        trang_thai = "Allele_Ensembl_khong_chuan"

    elif (
        tap_kidd.issubset(tap_ensembl)
        and tap_kidd_bo_sung.issubset(tap_ensembl)
    ):

        if doi_xung:

            trang_thai = "Doi_xung"

        else:

            trang_thai = "Ca_hai_huong_deu_phu_hop"

    elif tap_kidd.issubset(tap_ensembl):

        if tap_kidd == tap_ensembl:

            trang_thai = "Khop_truc_tiep"

        else:

            trang_thai = "Kidd_la_tap_con"

    elif tap_kidd_bo_sung.issubset(tap_ensembl):

        trang_thai = "Khop_sau_bo_sung"

    else:

        trang_thai = "Khong_khop_allele"

    thong_ke[trang_thai] += 1

    print(
        rsid,
        f"{nst}:{vi_tri}",
        "Kidd:", "/".join(sorted(tap_kidd)),
        "Ensembl:", allele_ensembl,
        "Strand:", strand,
        "Toa_do_khop:", toa_do_khop,
        trang_thai
    )


# ==========================================
# 7. Tổng hợp kết quả
# ==========================================

print("\n=== TỔNG HỢP KIỂM CHỨNG ===")

for ten, so_luong in thong_ke.items():

    print(f"{ten}: {so_luong}")

print("Số locus duy nhất:", len(cac_locus))

print(
    "Số SNP có trên 2 allele trong Ensembl:",
    len(cac_snp_nhieu_allele)
)

print("\n=== SNP CÓ NHIỀU ALLELE ===")

for rsid, allele in cac_snp_nhieu_allele:

    print(rsid, allele)

print("\n=== BẤT THƯỜNG MAPPING ===")

for rsid, ly_do in cac_snp_can_kiem_tra:

    print(rsid, ly_do)

print(
    "Số bản ghi bất thường:",
    len(cac_snp_can_kiem_tra)
)


# ==========================================
# 8. Kiểm chứng cuối cùng
# ==========================================

assert thong_ke["Manifest_khop"] == 55

assert thong_ke["Mapping_GRCh38_hop_le"] == 55

assert thong_ke["NST_khop"] == 55

assert thong_ke["Toa_do_CSV_khop"] == 55

assert thong_ke["Allele_CSV_khop_JSON"] == 55

assert len(cac_locus) == 55

assert not cac_snp_can_kiem_tra

print("\nKIỂM TRA TỌA ĐỘ: ĐẠT")

print(
    "Chưa kết luận REF/ALT và hướng allele Kidd."
)

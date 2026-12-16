
from pathlib import Path
from collections import Counter
import csv
import json
import xlrd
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

thu_muc_metadata = thu_muc_goc / "metadata"

thu_muc_panel = (
    thu_muc_goc / "data/processed/panels"
)


# ==========================================
# 2. Đọc allele từ file nguồn S2
# ==========================================

workbook = xlrd.open_workbook(
    str(
        thu_muc_metadata
        / "2041-2223-2-1-S2.XLS"
    )
)

sheet = workbook.sheet_by_name(
    "Frequency Table Supl 2"
)

assert sheet.cell_value(3, 0).strip() == "Site name"
assert sheet.cell_value(5, 0).strip() == "Alternate bases"

thong_tin_nguon = {}

for cot in range(2, sheet.ncols):

    rsid = str(
        sheet.cell_value(3, cot)
    ).strip().lower()

    allele = str(
        sheet.cell_value(5, cot)
    ).strip().upper()

    assert re.fullmatch(r"rs[0-9]+", rsid)

    assert re.fullmatch(r"[ACGT]/[ACGT]", allele)

    a, b = allele.split("/")

    assert a != b

    assert rsid not in thong_tin_nguon

    thong_tin_nguon[rsid] = {

        "Allele1": a,

        "Allele2": b
    }

workbook.release_resources()

assert len(thong_tin_nguon) == 128


# ==========================================
# 3. Hàm đọc CSV
# ==========================================

def doc_csv(duong_dan):

    with duong_dan.open(
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


# ==========================================
# 4. Đọc dữ liệu từ bài báo năm 2009
# ==========================================

bai_bao = doc_csv(

    thu_muc_panel

    / "seldin128_table_s1_2009.csv"
)

bai_bao_theo_rsid = {

    dong["rsid"]: dong

    for dong in bai_bao
}

assert len(bai_bao) == 128

assert (
    set(bai_bao_theo_rsid)
    == set(thong_tin_nguon)
)

print("=== DỮ LIỆU BÀI BÁO 2009 ===")

print("Số SNP:", len(bai_bao))

print("Số SNP chung với S2:", len(
    set(bai_bao_theo_rsid)
    & set(thong_tin_nguon)
))


# ==========================================
# 5. Đọc manifest và tọa độ cũ
# ==========================================

manifest = doc_csv(

    thu_muc_panel

    / "seldin_128_manifest.csv"
)

# Đọc bảng tọa độ của toàn bộ SNP

toa_do_tat_ca = doc_csv(
    thu_muc_panel
    / "panel_grch38_positions.csv"
)

# Kiểm tra rsID duy nhất trong bảng tọa độ

assert len(toa_do_tat_ca) == len({
    dong["rsid"]
    for dong in toa_do_tat_ca
})

# Lấy tọa độ dựa trên rsID thuộc Seldin-128

toa_do = [
    dong
    for dong in toa_do_tat_ca
    if dong["rsid"] in thong_tin_nguon
]

print("\n=== KIỂM TRA BẢNG TỌA ĐỘ ===")

print("Tổng bản ghi tọa độ:", len(toa_do_tat_ca))

print("Số tọa độ thuộc Seldin:", len(toa_do))

print(
    "Số bản ghi mang nhãn Seldin128:",
    sum(
        dong["panel"] == "Seldin128"
        for dong in toa_do
    )
)

print(
    "Số bản ghi dùng chung từ Kidd55:",
    sum(
        dong["panel"] == "Kidd55"
        for dong in toa_do
    )
)

manifest_theo_rsid = {

    dong["rsid"]: dong

    for dong in manifest
}

toa_do_theo_rsid = {

    dong["rsid"]: dong

    for dong in toa_do
}

assert len(manifest) == 128

assert len(toa_do) == 128

assert (
    set(thong_tin_nguon)
    == set(manifest_theo_rsid)
    == set(toa_do_theo_rsid)
)


# ==========================================
# 6. Đọc dữ liệu Ensembl đã lưu
# ==========================================

file_ensembl = (
    thu_muc_panel / "ensembl_raw.json"
)

du_lieu_ensembl = json.loads(

    file_ensembl.read_text(
        encoding="utf-8-sig"
    )
)

assert isinstance(du_lieu_ensembl, dict)

print("\n=== DỮ LIỆU ENSEMBL ===")

print(
    "Tổng rsID trong JSON:",
    len(du_lieu_ensembl)
)

print(
    "Số SNP Seldin có trong JSON:",
    len(
        set(thong_tin_nguon)
        & set(du_lieu_ensembl)
    )
)


# ==========================================
# 7. Chuẩn bị kiểm chứng mapping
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

phan_bo_nst = Counter()

cac_locus = {}

cac_snp_nhieu_allele = []

bat_thuong_mapping = []

bat_thuong_allele = []

print("\n=== KIỂM CHỨNG TỪNG SNP ===")


# ==========================================
# 8. Kiểm chứng từng rsID
# ==========================================

for rsid, nguon in thong_tin_nguon.items():

    dong_bai_bao = bai_bao_theo_rsid[rsid]

    dong_manifest = manifest_theo_rsid[rsid]

    dong_csv = toa_do_theo_rsid[rsid]

    a = nguon["Allele1"]

    b = nguon["Allele2"]

    # Đối chiếu allele với manifest cũ

    # Kiểm tra allele Seldin với manifest riêng

    assert dong_manifest["allele1"] == a

    assert dong_manifest["allele2"] == b

    thong_ke["Allele_nguon_khop"] += 1

    # Kiểm tra allele trong bảng tọa độ chung

    allele_csv = (
        dong_csv["source_allele1"],
        dong_csv["source_allele2"]
    )

    allele_seldin = (a, b)

    if allele_csv == allele_seldin:

        thong_ke["Allele_CSV_khop_thu_tu"] += 1

    elif set(allele_csv) == set(allele_seldin):

        thong_ke["Allele_CSV_dao_thu_tu"] += 1

        print(
            "Đảo thứ tự allele:",
            rsid,
            "| CSV:", allele_csv,
            "| Seldin:", allele_seldin
        )

    else:

        thong_ke["Allele_CSV_khong_khop"] += 1

        bat_thuong_allele.append(
            (
                rsid,
                "Allele bảng tọa độ khác nguồn Seldin",
                allele_csv,
                allele_seldin
            )
        )

    # Kiểm tra dữ liệu Ensembl

    ban_ghi = du_lieu_ensembl.get(rsid)

    if not ban_ghi:

        bat_thuong_mapping.append(
            (rsid, "Thiếu dữ liệu Ensembl")
        )

        continue

    # Chỉ xét mapping GRCh38 trên NST thường

    cac_mapping = [

        m for m in ban_ghi.get("mappings", [])

        if m.get("assembly_name") == "GRCh38"

        and m.get("coord_system") == "chromosome"

        and str(m.get("seq_region_name"))
        in nst_thuong
    ]

    if len(cac_mapping) != 1:

        bat_thuong_mapping.append(

            (
                rsid,
                f"Số mapping: {len(cac_mapping)}"
            )
        )

        continue

    mapping = cac_mapping[0]

    nst = str(mapping["seq_region_name"])

    vi_tri = int(mapping["start"])

    strand = mapping["strand"]

    allele_ensembl = mapping["allele_string"]

    # Kiểm tra cấu trúc SNP

    if (

        vi_tri <= 0

        or mapping["start"] != mapping["end"]

        or ban_ghi.get("var_class") != "SNP"

    ):

        bat_thuong_mapping.append(
            (rsid, "Cấu trúc SNP không phù hợp")
        )

        continue

    thong_ke["Mapping_GRCh38_hop_le"] += 1

    # Đối chiếu chromosome với bài báo

    nst_bai_bao = str(
        dong_bai_bao["chrom_bai_bao"]
    ).strip()

    nst_khop = nst == nst_bai_bao

    if nst_khop:

        thong_ke["NST_khop_bai_bao"] += 1

    else:

        bat_thuong_mapping.append(
            (rsid, "NST khác bài báo")
        )

    # Đối chiếu tọa độ với CSV cũ

    toa_do_khop = (

        dong_csv["grch38_chrom"] == nst

        and dong_csv["grch38_pos"] == str(vi_tri)
    )

    if toa_do_khop:

        thong_ke["Toa_do_CSV_khop"] += 1

    else:

        bat_thuong_mapping.append(
            (rsid, "Tọa độ CSV khác JSON")
        )

    if dong_csv["mapped"] != "True":

        bat_thuong_mapping.append(
            (rsid, "CSV cũ chưa xác nhận mapping")
        )

    # Kiểm tra allele Ensembl trong CSV

    if (
        dong_csv["ensembl_alleles"]
        == allele_ensembl
    ):

        thong_ke["Allele_CSV_khop_JSON"] += 1

    else:

        bat_thuong_mapping.append(
            (rsid, "Allele CSV khác JSON")
        )

    # Kiểm tra locus trùng

    locus = (nst, vi_tri)

    if locus in cac_locus:

        bat_thuong_mapping.append(

            (
                rsid,
                f"Trùng locus với {cac_locus[locus]}"
            )
        )

    else:

        cac_locus[locus] = rsid

    phan_bo_nst[nst] += 1

    # ======================================
    # 9. Kiểm chứng tập allele
    # ======================================

    tap_seldin = {a, b}

    tap_seldin_bo_sung = {

        bo_sung[x]

        for x in tap_seldin
    }

    tap_ensembl = set(
        allele_ensembl.split("/")
    )

    if len(tap_ensembl) > 2:

        cac_snp_nhieu_allele.append(

            (rsid, allele_ensembl)
        )

    if strand == 1:

        thong_ke["Mapping_strand_duong"] += 1

    if strand != 1:

        trang_thai = "Can_kiem_tra_mapping_strand"

    elif not tap_ensembl.issubset(set(bo_sung)):

        trang_thai = "Allele_Ensembl_khong_chuan"

    elif (

        tap_seldin.issubset(tap_ensembl)

        and tap_seldin_bo_sung.issubset(
            tap_ensembl
        )

    ):

        trang_thai = "Ca_hai_huong_deu_phu_hop"

    elif tap_seldin.issubset(tap_ensembl):

        if tap_seldin == tap_ensembl:

            trang_thai = "Khop_truc_tiep"

        else:

            trang_thai = "Seldin_la_tap_con"

    elif tap_seldin_bo_sung.issubset(tap_ensembl):

        trang_thai = "Khop_sau_bo_sung"

    else:

        trang_thai = "Khong_khop_allele"

    thong_ke[trang_thai] += 1

    if trang_thai in {

        "Can_kiem_tra_mapping_strand",

        "Allele_Ensembl_khong_chuan",

        "Khong_khop_allele"

    }:

        bat_thuong_allele.append(

            (rsid, trang_thai)
        )

    print(

        rsid,

        f"{nst}:{vi_tri}",

        "Seldin:", f"{a}/{b}",

        "Ensembl:", allele_ensembl,

        "Strand:", strand,

        "NST khớp:", nst_khop,

        "Tọa độ khớp:", toa_do_khop,

        trang_thai
    )


# ==========================================
# 10. Tổng hợp kết quả
# ==========================================

print("\n=== TỔNG HỢP KIỂM CHỨNG ===")

for ten, so_luong in sorted(
    thong_ke.items()
):

    print(f"{ten}: {so_luong}")

print("Số locus duy nhất:", len(cac_locus))

print(
    "Số NST chứa SNP:",
    len(phan_bo_nst)
)

print(
    "Số SNP có trên 2 allele trong Ensembl:",
    len(cac_snp_nhieu_allele)
)

print("\n=== PHÂN BỐ SNP THEO NST ===")

for nst, so_luong in sorted(

    phan_bo_nst.items(),

    key=lambda x: int(x[0])
):

    print(f"NST {nst}: {so_luong} SNP")

print("\n=== SNP CÓ NHIỀU ALLELE ===")

for rsid, allele in cac_snp_nhieu_allele:

    print(rsid, allele)

print("\n=== BẤT THƯỜNG MAPPING ===")

for ban_ghi in bat_thuong_mapping:

    print(ban_ghi)

print(
    "Tổng số bất thường mapping:",
    len(bat_thuong_mapping)
)

print("\n=== BẤT THƯỜNG ALLELE ===")

for ban_ghi in bat_thuong_allele:

    print(ban_ghi)

print(
    "Tổng số bất thường allele:",
    len(bat_thuong_allele)
)


# ==========================================
# 11. Kiểm chứng cuối cùng
# ==========================================

assert thong_ke["Allele_nguon_khop"] == 128

assert thong_ke["Allele_CSV_khong_khop"] == 0

assert (
    thong_ke["Allele_CSV_khop_thu_tu"]
    + thong_ke["Allele_CSV_dao_thu_tu"]
) == 128

assert thong_ke["Mapping_GRCh38_hop_le"] == 128

assert thong_ke["NST_khop_bai_bao"] == 128

assert thong_ke["Toa_do_CSV_khop"] == 128

assert thong_ke["Allele_CSV_khop_JSON"] == 128

assert len(cac_locus) == 128

assert len(phan_bo_nst) == 22

assert not bat_thuong_mapping

print("\nKIỂM TRA TỌA ĐỘ: ĐẠT")

if bat_thuong_allele:

    print("ALLELE: CẦN KIỂM TRA THÊM")

else:

    print("ALLELE: KHÔNG PHÁT HIỆN BẤT THƯỜNG")

print("Chưa kết luận REF/ALT trong VCF.")

print("Không thay đổi dữ liệu nguồn.")

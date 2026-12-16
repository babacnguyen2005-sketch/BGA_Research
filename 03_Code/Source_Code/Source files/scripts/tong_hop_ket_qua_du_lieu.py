"""
Tong hop ket qua Phan 1-5 de cong bo GitHub.

Cong thuc:

    N = sum(n_i)

    G = sum(1, i = 1..G)

    G_k = sum(I(n_i = k), i = 1..G)

    N_k = k * G_k

    Mean_Group_Size = N / G

    R_train = N_train / N * 100

    R_test = N_test / N * 100

    N_train + N_test = N

    G_train + G_test = G

    N_validation_total = sum(N_validation_f, f = 1..5)

    N_SNP_genome = sum(N_SNP_c, c = 1..22)

    N_union = |Gabara5 U Kidd55 U Seldin128|

    N_genotype = N_sample * N_SNP

    Missing_pct = N_missing / N_genotype * 100

Trong do:
    N: tong so ca the.
    G: tong so nhom gia dinh.
    n_i: so ca the trong nhom gia dinh i.
    G_k: so nhom gia dinh co kich thuoc k.
    N_k: so ca the thuoc cac nhom kich thuoc k.
    I: ham chi thi, bang 1 neu dieu kien dung.
    f: fold Cross-validation.
    c: nhiem sac the.
    N_union: so SNP phan biet trong hop cac panel.
    N_missing: so o genotype bi thieu.

Phuong phap:
    - Doc bao cao kiem chung du lieu.
    - Tong hop phan bo kich thuoc nhom gia dinh.
    - So sanh Pedigree va Pedigree + KING.
    - Kiem tra panel tham chieu.
    - Doi chieu Train/Test va CV voi file khoa.
    - Tong hop genotype cua 22 NST.
    - Giu cac bang thong ke cap population.

Gia dinh:
    - Du lieu Phan 1-5 da hoan thanh.
    - GenomeBuild la GRCh38.
    - Chi su dung 22 nhiem sac the thuong.
    - Khong chay lai KING, QC hoac ML.
    - Khong cong bo SampleID, FamilyGroup,
      genotype ca the va cap ho hang cu the.
    - Chi tong hop ket qua da co.
"""

from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd


goc = Path(__file__).resolve().parents[1]

nguon = goc / "data/processed"

source_code = (
    goc.parent
    / "BGA_GitHub"
    / "03_Code"
    / "Source_Code"
)

results = source_code / "Results"

cac_nst = set(range(1, 23))

cac_fold = set(range(1, 6))

cac_bang = {}


def kiem_tra(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def doc_csv(ten):

    return pd.read_csv(
        nguon / ten,
        encoding="utf-8-sig"
    )


def doc_json(ten):

    with (nguon / ten).open(
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def tinh_sha256(file):

    with file.open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def kiem_tra_sha256(duong_dan, sha256):

    kiem_tra(
        tinh_sha256(goc / duong_dan) == sha256,
        f"SHA256 khong khop: {duong_dan}"
    )


def them_bang(thu_muc, ten, df):

    cac_bang[(thu_muc, ten)] = df.copy()


def kiem_tra_nst(df, cot="NST"):

    nst = (
        df[cot]
        .astype(str)
        .str.lower()
        .str.replace("chr", "", regex=False)
        .astype(int)
    )

    kiem_tra(
        len(df) == 22
        and set(nst) == cac_nst,
        f"Khong du 22 NST: {cot}"
    )


def kiem_tra_dung(df, cac_cot):

    for cot in cac_cot:

        gia_tri = (
            df[cot]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        kiem_tra(
            gia_tri.isin(
                ["true", "1", "1.0"]
            ).all(),
            f"Kiem chung khong dat: {cot}"
        )


kiem_tra(
    source_code.is_dir(),
    "Chua tao bo ho so GitHub"
)


# Doc file khoa thiet ke thuc nghiem

khoa = doc_json(
    "splits/khoa_thiet_ke_thuc_nghiem.json"
)

kiem_tra(
    khoa["Trang_thai"] == "DA_CO_DINH",
    "Thiet ke thuc nghiem chua duoc khoa"
)

kiem_tra(
    khoa["GenomeBuild"] == "GRCh38",
    "Sai GenomeBuild"
)

so_ca_the = khoa["So_ca_the"]

so_nhom = khoa["So_nhom_gia_dinh"]

so_population = khoa["So_population"]

so_superpopulation = khoa["So_superpopulation"]

so_train = khoa["Train"]["So_ca_the"]

so_test = khoa["Test"]["So_ca_the"]

nhom_train = khoa["Train"]["So_nhom_gia_dinh"]

nhom_test = khoa["Test"]["So_nhom_gia_dinh"]

kiem_tra(
    so_train + so_test == so_ca_the,
    "Sai tong so ca the"
)

kiem_tra(
    nhom_train + nhom_test == so_nhom,
    "Sai tong so nhom gia dinh"
)


# 1. Kiem chung du lieu

muc = "01_Kiem_chung_du_lieu"

raw = doc_csv("raw_manifest.csv")

header = doc_csv("header_manifest.csv")

index = doc_csv("index_query_manifest.csv")

for df in [raw, header, index]:

    kiem_tra_nst(df, "chrom")


kiem_tra_dung(
    raw,
    ["size_ok", "header_ok", "crc_ok"]
)

kiem_tra_dung(
    header,
    [
        "same_samples",
        "same_order",
        "index_exists",
        "index_magic_ok"
    ]
)

kiem_tra_dung(
    index,
    ["matched", "query_ok"]
)

kiem_tra(
    (raw["samples"] == so_ca_the).all(),
    "Sai so mau raw"
)

kiem_tra(
    (header["samples"] == so_ca_the).all(),
    "Sai so mau header"
)

kiem_tra_dung(
    header,
    ["unique_samples"]
)

kiem_tra(
    (
        raw["local_bytes"]
        == raw["remote_bytes"]
    ).all(),
    "Dung luong raw khong khop"
)

tong_hop_du_lieu = pd.DataFrame([{
    "GenomeBuild": khoa["GenomeBuild"],
    "So_NST": len(raw),
    "So_ca_the": so_ca_the,
    "So_population": so_population,
    "So_superpopulation": so_superpopulation,
    "Dung_luong_VCF_byte": int(
        raw["local_bytes"].sum()
    ),
    "Dung_luong_VCF_GiB": (
        raw["local_bytes"].sum() / 1024**3
    ),
    "So_file_kiem_chung_dat": len(raw),
    "So_header_dat": len(header),
    "So_index_query_dat": len(index)
}])

them_bang(
    muc,
    "tong_hop_du_lieu_dau_vao.csv",
    tong_hop_du_lieu
)

# Khong dua duong dan may ca nhan vao Results

them_bang(
    muc,
    "raw_manifest.csv",
    raw.drop(columns=["path", "error"])
)

them_bang(
    muc,
    "header_manifest.csv",
    header
)

them_bang(
    muc,
    "index_query_manifest.csv",
    index.drop(columns=["warning_or_error"])
)


# 2. Phan nhom gia dinh

muc = "02_Phan_nhom_gia_dinh"

pedigree = doc_csv(
    "family_group_sizes_3202.csv"
)

king = doc_csv(
    "family_group_king_sizes_3202.csv"
)

kiem_tra(
    pedigree["FamilyGroup"].is_unique,
    "Trung nhom Pedigree"
)

kiem_tra(
    king["FamilyGroupFinal"].is_unique,
    "Trung nhom KING"
)

kiem_tra(
    len(king) == so_nhom,
    "Sai so nhom KING"
)

cac_dong = []

cac_phan_bo = []

for phuong_phap, df, cot in [
    ("Pedigree", pedigree, "GroupSize"),
    ("Pedigree_KING", king, "So_mau")
]:

    kich_thuoc = df[cot]

    kiem_tra(
        (kich_thuoc > 0).all()
        and (kich_thuoc % 1 == 0).all(),
        f"Sai kich thuoc nhom: {phuong_phap}"
    )

    kiem_tra(
        kich_thuoc.sum() == so_ca_the,
        f"Sai tong ca the: {phuong_phap}"
    )

    cac_dong.append({
        "Phuong_phap": phuong_phap,
        "So_ca_the": int(kich_thuoc.sum()),
        "So_nhom": len(df),
        "So_nhom_singleton": int(
            (kich_thuoc == 1).sum()
        ),
        "So_nhom_nhieu_thanh_vien": int(
            (kich_thuoc > 1).sum()
        ),
        "So_ca_the_nhom_nhieu_thanh_vien": int(
            kich_thuoc[kich_thuoc > 1].sum()
        ),
        "Kich_thuoc_nhom_lon_nhat": int(
            kich_thuoc.max()
        ),
        "Kich_thuoc_nhom_TB": kich_thuoc.mean()
    })

    phan_bo = (
        kich_thuoc.value_counts()
        .sort_index()
        .rename_axis("Kich_thuoc_nhom")
        .reset_index(name="So_nhom")
    )

    phan_bo.insert(
        0,
        "Phuong_phap",
        phuong_phap
    )

    phan_bo["So_ca_the"] = (
        phan_bo["Kich_thuoc_nhom"]
        * phan_bo["So_nhom"]
    )

    phan_bo["Ty_le_nhom_pct"] = (
        phan_bo["So_nhom"] / len(df) * 100
    )

    phan_bo["Ty_le_ca_the_pct"] = (
        phan_bo["So_ca_the"] / so_ca_the * 100
    )

    cac_phan_bo.append(phan_bo)


so_sanh_gia_dinh = pd.DataFrame(cac_dong)

them_bang(
    muc,
    "so_sanh_pedigree_king.csv",
    so_sanh_gia_dinh
)

them_bang(
    muc,
    "phan_bo_kich_thuoc_nhom_gia_dinh.csv",
    pd.concat(cac_phan_bo, ignore_index=True)
)

quan_he = doc_csv(
    "king/thong_ke_quan_he_king.csv"
)

kiem_tra(
    quan_he["So_cap"].sum()
    == so_ca_the * (so_ca_the - 1) // 2,
    "Sai tong so cap KING"
)

them_bang(
    muc,
    "thong_ke_quan_he_king.csv",
    quan_he
)

snp_king = doc_csv(
    "king/thong_ke_snp_king.csv"
)

kiem_tra_nst(snp_king)

kiem_tra(
    (snp_king["So_mau"] == so_ca_the).all(),
    "Sai so mau KING"
)

kiem_tra(
    (
        snp_king["SNP_ban_dau"]
        >= snp_king["SNP_sau_QC"]
    ).all(),
    "Sai so SNP KING sau QC"
)

kiem_tra(
    (
        snp_king["SNP_sau_QC"]
        - snp_king["SNP_loai_LD"]
        == snp_king["SNP_sau_LD"]
    ).all(),
    "Sai so SNP KING sau LD"
)

them_bang(
    muc,
    "thong_ke_snp_king.csv",
    snp_king
)

cot_snp = [
    "SNP_ban_dau",
    "SNP_sau_QC",
    "SNP_loai_LD",
    "SNP_sau_LD"
]

tong_hop_snp_king = (
    snp_king[cot_snp]
    .sum()
    .to_frame()
    .T
)

them_bang(
    muc,
    "tong_hop_snp_king.csv",
    tong_hop_snp_king
)


# 3. Panel tham chieu

muc = "03_Panel_tham_chieu"

manifest = doc_csv(
    "panels/manifest_ket_hop170_chinh_thuc.csv"
)

kiem_tra(
    len(manifest) == 170
    and manifest["rsid"].is_unique
    and manifest["VCF_ID"].is_unique,
    "Sai manifest hop 170 SNP"
)

kiem_tra(
    (manifest["GenomeBuild"] == "GRCh38").all(),
    "Sai GenomeBuild panel"
)

cac_panel = {
    "Gabara5": (
        5,
        "manifest_gabara5_chinh_thuc.csv"
    ),
    "Kidd55": (
        55,
        "manifest_kidd55_chinh_thuc.csv"
    ),
    "Seldin128": (
        128,
        "manifest_seldin128_chinh_thuc.csv"
    )
}

cac_dong = []

for panel, (so_snp, ten) in cac_panel.items():

    kiem_tra(
        manifest[panel].isin([0, 1]).all(),
        f"Sai cot thanh vien panel: {panel}"
    )

    tap_snp = set(
        manifest.loc[
            manifest[panel] == 1,
            "rsid"
        ]
    )

    df = doc_csv(f"panels/{ten}")

    kiem_tra(
        len(df) == so_snp
        and len(tap_snp) == so_snp,
        f"Sai so SNP: {panel}"
    )

    kiem_tra(
        set(df["rsid"]) == tap_snp,
        f"Manifest khong khop: {panel}"
    )

    cac_dong.append({
        "Panel": panel,
        "So_SNP": so_snp,
        "GenomeBuild": "GRCh38"
    })

    them_bang(muc, ten, df)


kiem_tra(
    (
        manifest[list(cac_panel)].sum(axis=1)
        >= 1
    ).all(),
    "Co SNP khong thuoc panel nao"
)

kiem_tra(
    (
        manifest.loc[
            manifest["Gabara5"] == 1,
            "Kidd55"
        ] == 1
    ).all(),
    "Gabara5 khong phai tap con Kidd55"
)

cac_dong.append({
    "Panel": "Ket_hop",
    "So_SNP": len(manifest),
    "GenomeBuild": "GRCh38"
})

them_bang(
    muc,
    "tong_hop_panel_tham_chieu.csv",
    pd.DataFrame(cac_dong)
)

them_bang(
    muc,
    "manifest_ket_hop170_chinh_thuc.csv",
    manifest
)

cac_giao = []

for a in cac_panel:

    for b in cac_panel:

        so_giao = int(
            (
                (manifest[a] == 1)
                & (manifest[b] == 1)
            ).sum()
        )

        cac_giao.append({
            "Panel_1": a,
            "Panel_2": b,
            "So_SNP_giao": so_giao
        })

them_bang(
    muc,
    "giao_giua_cac_panel.csv",
    pd.DataFrame(cac_giao)
)


# 4. Train/Test va Cross-validation

muc = "04_Train_Test_CV"

cac_file_khoa = [
    "bao_cao_cv_folds.csv",
    "bao_cao_kiem_chung_train_test.json",
    "phan_bo_cv_population.csv"
]

for ten in cac_file_khoa:

    duong_dan = f"data/processed/splits/{ten}"

    kiem_tra_sha256(
        duong_dan,
        khoa["SHA256_file_dau_vao"][duong_dan]
    )


bao_cao_split = doc_json(
    "splits/bao_cao_kiem_chung_train_test.json"
)

kiem_tra(
    bao_cao_split["Trang_thai"] == "DAT"
    and bao_cao_split["SHA256_khop"],
    "Train/Test chua duoc kiem chung"
)

for cot, gia_tri in {
    "So_ca_the": so_ca_the,
    "So_train": so_train,
    "So_test": so_test,
    "So_nhom_train": nhom_train,
    "So_nhom_test": nhom_test,
    "SampleID_trung": 0,
    "Nhom_bi_chia": 0,
    "So_cap_king_khac_nhom": 0,
    "So_cap_king_khac_tap": 0
}.items():

    kiem_tra(
        bao_cao_split[cot] == gia_tri,
        f"Sai ket qua Train/Test: {cot}"
    )


kiem_tra(
    bao_cao_split["Nguong_kinship"]
    == khoa["Nguong_kinship"],
    "Sai nguong kinship"
)

kiem_tra(
    bao_cao_split["So_cap_trong_train"]
    + bao_cao_split["So_cap_trong_test"]
    == bao_cao_split["So_cap_king_da_kiem_tra"],
    "Sai tong cap KING trong Train/Test"
)

them_bang(
    muc,
    "tong_hop_train_test.csv",
    pd.DataFrame([
        {
            "Tap": "Train",
            "So_ca_the": so_train,
            "So_nhom_gia_dinh": nhom_train,
            "So_cap_king_gan": (
                bao_cao_split["So_cap_trong_train"]
            ),
            "Ty_le_ca_the_pct": (
                so_train / so_ca_the * 100
            )
        },
        {
            "Tap": "Test",
            "So_ca_the": so_test,
            "So_nhom_gia_dinh": nhom_test,
            "So_cap_king_gan": (
                bao_cao_split["So_cap_trong_test"]
            ),
            "Ty_le_ca_the_pct": (
                so_test / so_ca_the * 100
            )
        }
    ])
)

them_bang(
    muc,
    "kiem_chung_king_train_test.csv",
    pd.DataFrame(bao_cao_split["Chi_tiet_king"])
)

cv = doc_csv("splits/bao_cao_cv_folds.csv")

kiem_tra(
    len(cv) == 5
    and set(cv["Fold"]) == cac_fold,
    "Khong du 5 fold"
)

kiem_tra(
    (
        cv["So_train"] + cv["So_validation"]
        == so_train
    ).all(),
    "Sai so ca the CV"
)

kiem_tra(
    (
        cv["Nhom_train"] + cv["Nhom_validation"]
        == nhom_train
    ).all(),
    "Sai so nhom CV"
)

kiem_tra(
    cv["So_validation"].sum() == so_train,
    "Sai tong so validation"
)

kiem_tra(
    cv["Nhom_validation"].sum() == nhom_train,
    "Sai tong so nhom validation"
)

kiem_tra(
    (cv["Nhom_trung"] == 0).all()
    and khoa["So_cap_king_khac_fold"] == 0,
    "Phat sinh leakage giua cac fold"
)

kiem_tra(
    (cv["Population_train"] == so_population).all()
    and (
        cv["Population_validation"] == so_population
    ).all(),
    "Thieu population trong CV"
)

them_bang(
    muc,
    "bao_cao_cv_folds.csv",
    cv
)

population = doc_csv(
    "splits/phan_bo_population.csv"
)

superpopulation = doc_csv(
    "splits/phan_bo_superpopulation.csv"
)

for df, cot, so_lop in [
    (population, "Population", so_population),
    (
        superpopulation,
        "Superpopulation",
        so_superpopulation
    )
]:

    kiem_tra(
        len(df) == so_lop
        and df[cot].is_unique,
        f"Sai so lop: {cot}"
    )

    kiem_tra(
        df["So_ca_the"].sum() == so_ca_the,
        f"Sai tong ca the: {cot}"
    )

them_bang(
    muc,
    "phan_bo_population.csv",
    population
)

them_bang(
    muc,
    "phan_bo_superpopulation.csv",
    superpopulation
)

cv_pop = doc_csv(
    "splits/phan_bo_cv_population.csv"
)

kiem_tra(
    len(cv_pop) == 130
    and not cv_pop.duplicated(
        ["Fold", "Population"]
    ).any(),
    "Sai bang phan bo CV population"
)

for fold in sorted(cac_fold):

    df = cv_pop[cv_pop["Fold"] == fold]

    dong = cv[cv["Fold"] == fold].iloc[0]

    kiem_tra(
        set(df["Population"])
        == set(population["Population"]),
        f"Thieu population: fold{fold}"
    )

    kiem_tra(
        df["So_train"].sum() == dong["So_train"]
        and df["So_validation"].sum()
        == dong["So_validation"],
        f"Sai phan bo mau: fold{fold}"
    )

    kiem_tra(
        (
            df["So_train"] + df["So_validation"]
            == df["Tong"]
        ).all(),
        f"Sai tong population: fold{fold}"
    )

them_bang(
    muc,
    "phan_bo_cv_population.csv",
    cv_pop
)


# 5. Genotype

muc = "05_Genotype"

genome = doc_csv(
    "genome_train/bao_cao/thong_ke_genome_train.csv"
)

kiem_tra_nst(genome)

kiem_tra(
    (genome["So_ca_the"] == so_train).all(),
    "Sai so ca the genome train"
)

kiem_tra(
    (genome["So_ID_lap"] == 0).all(),
    "Phat sinh Variant ID trung lap"
)

tong_snp = int(genome["So_SNP"].sum())

kiem_tra(
    tong_snp == khoa["QC_genome"]["So_SNP_ban_dau"],
    "Tong SNP genome khong khop file khoa"
)

them_bang(
    muc,
    "thong_ke_genome_train.csv",
    genome
)

dung_luong_mib = genome[
    ["PGEN_MiB", "PVAR_MiB", "PSAM_MiB"]
].sum().sum()

them_bang(
    muc,
    "tong_hop_genome_train.csv",
    pd.DataFrame([{
        "So_NST": len(genome),
        "So_ca_the": so_train,
        "So_SNP": tong_snp,
        "So_ID_lap": int(
            genome["So_ID_lap"].sum()
        ),
        "So_vi_tri_nhieu_record": int(
            genome["So_vi_tri_nhieu_record"].sum()
        ),
        "Tong_o_genotype": so_train * tong_snp,
        "Dung_luong_MiB": dung_luong_mib,
        "Dung_luong_GiB": dung_luong_mib / 1024
    }])
)

dosage = doc_csv(
    "genotypes/tong_hop_dosage_panel.csv"
)

kiem_tra(
    len(dosage) == 3
    and set(dosage["Panel"]) == set(cac_panel),
    "Sai bang dosage panel"
)

for _, dong in dosage.iterrows():

    panel = dong["Panel"]

    kiem_tra(
        dong["So_ca_the"] == so_train
        and dong["So_SNP"] == cac_panel[panel][0],
        f"Sai kich thuoc dosage: {panel}"
    )

    kiem_tra(
        dong["So_o_genotype"]
        == dong["So_ca_the"] * dong["So_SNP"],
        f"Sai tong o genotype: {panel}"
    )

    kiem_tra(
        0 <= dong["Missing"]
        <= dong["So_o_genotype"],
        f"Sai so missing: {panel}"
    )

dosage["Missing_pct"] = (
    dosage["Missing"]
    / dosage["So_o_genotype"]
    * 100
)

them_bang(
    muc,
    "tong_hop_dosage_panel.csv",
    dosage
)

aim = doc_csv(
    "genotypes/aim_benchmark_full/tong_hop/"
    "tong_hop_genotype_aim.csv"
)

kiem_tra(
    len(aim) == 7
    and aim["Cap"].is_unique
    and (aim["So_fold"] == 5).all(),
    "Sai tong hop genotype AIM"
)

for cot in ["GST_mean", "In_mean", "MI_mean"]:

    kiem_tra(
        (
            aim["SNP_union_mean"] >= aim[cot]
        ).all(),
        f"Sai kich thuoc union: {cot}"
    )

kiem_tra(
    (
        aim["SNP_union_min"]
        <= aim["SNP_union_mean"]
    ).all()
    and (
        aim["SNP_union_mean"]
        <= aim["SNP_union_max"]
    ).all(),
    "Sai phan bo kich thuoc union"
)

them_bang(
    muc,
    "tong_hop_genotype_aim.csv",
    aim
)


# 6. Xuat ket qua sau khi kiem tra

for (thu_muc, ten), df in cac_bang.items():

    dich = results / thu_muc

    dich.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        dich / ten,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f"
    )


# 7. Luu source code tong hop

file_script = (
    source_code
    / "Source files/scripts"
    / Path(__file__).name
)

shutil.copy2(
    Path(__file__),
    file_script
)


# 8. Ket qua

print(f"Kiem chung du lieu: {len(raw)}/22 NST")

print(f"So ca the: {so_ca_the:,}")

print(f"Nhom Pedigree: {len(pedigree):,}")

print(f"Nhom Pedigree + KING: {len(king):,}")

print(
    f"So nhom giam: "
    f"{len(pedigree) - len(king):,}"
)

print(
    f"SNP KING sau QC: "
    f"{snp_king['SNP_sau_QC'].sum():,}"
)

print(
    f"SNP KING sau LD: "
    f"{snp_king['SNP_sau_LD'].sum():,}"
)

print("Panel tham chieu: 5/55/128/170 SNP")

print(f"Train/Test: {so_train}/{so_test}")

print("Cross-validation: 5/5 OK")

print("SHA256 bao cao split/CV: 3/3 OK")

print(f"Genome Train: {len(genome)}/22 NST")

print(f"SNP Genome Train: {tong_snp:,}")

print(f"Genotype AIM: {len(aim)}/7 cap")

print(f"So bang da xuat: {len(cac_bang)}")

print(f"Ket qua: {results}")
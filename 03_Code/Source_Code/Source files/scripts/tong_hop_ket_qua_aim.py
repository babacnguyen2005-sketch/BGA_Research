
"""
Tong hop ket qua AIM Selection de dua len GitHub.

1. Quy mo tinh diem AIM

N_SNP = sum(N_f), f = 1,...,5

N_diem = N_SNP * M * C

Trong do:
    N_f: so SNP dat MAC >= 5 cua fold f.
    M = 3: GST, In, MI.
    C = 7: 5, 26, AFR, AMR, EAS, EUR, SAS.

2. Tong hop diem AIM qua 5 fold

Mean_5_fold = sum(Mean_f) / F

Std_5_fold = sqrt(
    sum((Mean_f - Mean_5_fold)^2) / (F - 1)
)

Max_5_fold = max(Max_f)

Mean_co_trong_so = sum(N_f * Mean_f) / sum(N_f)

Trong do:
    F = 5: so fold.
    Mean_f: diem AIM trung binh cua fold f.
    Max_f: diem AIM lon nhat cua fold f.
    Std_5_fold: do lech chuan giua cac fold.

3. Quy mo cau hinh LD

N_LD = F * C * T * M * L

N_panel = N_LD * S

Trong do:
    T = 3: Top 0.1%, 0.5%, 1%.
    L = 3: so cau hinh LD.
    S = 2: Union va Top_rieng.

4. Ty le giam SNP sau LD

Giam_pct = 100 * (N_truoc - N_sau) / N_truoc

5. Do on dinh Jaccard

J(A, B) = |A giao B| / |A hop B|

So cap fold = F * (F - 1) / 2 = 10

6. Phuong phap va gia dinh

    - Su dung ket qua Phan 7 da duoc khoa.
    - Kiem tra day du 22 NST, 5 fold, 7 cap.
    - Doi chieu so SNP voi ket qua MAC5.
    - Kiem tra SHA256 cua bao cao diem AIM.
    - Kiem tra tinh nhat quan giua cac bang LD.
    - Giu nguyen cac bang thong ke nguon.
    - Khong tinh lai diem AIM hoac LD.
    - Khong sao chep mang NPY va genotype.
    - Khong chon cau hinh AIM/LD toi uu.
    - Khong su dung tap Test.
    - Cac fold co the chua cung SNP.
      Tong luot SNP khong phai so SNP duy nhat.
"""

from pathlib import Path
from itertools import product, combinations
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[1]

du_lieu = goc / "data" / "processed"

thu_muc_aim = du_lieu / "aim_selection"

github = goc.parent / "BGA_GitHub"

source_code = github / "03_Code" / "Source_Code"

ket_qua = source_code / "Results" / "07_AIM_Selection"

thu_muc_script = source_code / "Source files" / "scripts"

cac_fold = list(range(1, 6))
cac_nst = list(range(1, 23))

cac_cap = ["5", "26", "AFR", "AMR", "EAS", "EUR", "SAS"]

cac_phuong_phap = ["GST", "In", "MI"]

cac_top = [0.1, 0.5, 1.0]

cac_ld = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

cac_chien_luoc = ["Union", "Top_rieng"]

cac_cot_diem = [
    f"{phuong_phap}_{cap}"
    for cap in cac_cap
    for phuong_phap in cac_phuong_phap
]


def kiem_tra(dieu_kien, thong_bao):
    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(file):
    sha = hashlib.sha256()

    with open(file, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)

    return sha.hexdigest()


def doc_json(file):
    with open(file, encoding="utf-8-sig") as f:
        return json.load(f)


def doc_csv(file):
    df = pd.read_csv(file)

    if "Cap" in df.columns:
        df["Cap"] = df["Cap"].astype(str)

    kiem_tra(
        not df.isna().any().any(),
        f"Co gia tri thieu: {file.name}"
    )

    return df


def kiem_tra_to_hop(df, cot, du_kien, ten):
    thuc_te = set(
        df[cot].itertuples(index=False, name=None)
    )

    kiem_tra(
        len(df) == len(thuc_te),
        f"Trung to hop: {ten}"
    )

    kiem_tra(
        thuc_te == set(du_kien),
        f"Thieu hoac sai to hop: {ten}"
    )


def kiem_tra_gan_bang(a, b, ten, atol=1e-6):
    kiem_tra(
        np.allclose(
            a,
            b,
            rtol=0,
            atol=atol
        ),
        f"Sai gia tri: {ten}"
    )


# 1. Kiem tra thu muc GitHub va khoa Phan 7

kiem_tra(
    source_code.is_dir(),
    "Khong tim thay thu muc Source_Code"
)

file_khoa = thu_muc_aim / "khoa_aim_selection.json"

kiem_tra(
    tinh_sha256(file_khoa)
    == "332bc3c67d365be826a621e59897c93267abdde52eda803f3c803de12ee8471f",
    "SHA256 khoa AIM Selection khong khop"
)

file_tong_hop = (
    thu_muc_aim
    / "diem_aim"
    / "tong_hop_genome.json"
)

bao_cao = doc_json(file_tong_hop)

kiem_tra(
    bao_cao["Trang_thai"] == "DA_KIEM_CHUNG",
    "Bao cao diem AIM chua duoc kiem chung"
)

kiem_tra(
    bao_cao["So_NST"] == 22
    and bao_cao["So_fold"] == 5
    and bao_cao["So_to_hop"] == 110,
    "Sai quy mo tinh diem AIM"
)

kiem_tra(
    bao_cao["So_cot_diem"] == 21
    and set(bao_cao["Cot_diem"]) == set(cac_cot_diem),
    "Sai danh sach cot diem AIM"
)

kiem_tra(
    bao_cao["MAC_toi_thieu"] == 5
    and bao_cao["Loc_lai_MAC_local"] is False
    and bao_cao["Kiem_tra_MI_ge_In"] is True
    and bao_cao["Loc_theo_diem_AIM"] is False,
    "Sai cau hinh tinh diem AIM"
)


# 2. Doc cac bang thong ke nguon

danh_sach_file = {
    "diem_fold":
        "diem_aim/tong_hop_diem_theo_fold.csv",

    "diem_nst":
        "diem_aim/tong_hop_diem_theo_nst.csv",

    "mac":
        "ld_genome/tong_hop/mac_theo_fold.csv",

    "ld":
        "ld_genome/tong_hop/ld_theo_fold.csv",

    "panel":
        "ld_genome/tong_hop/cau_hinh_panel_theo_fold.csv",

    "jaccard":
        "ld_genome/tong_hop/jaccard_giua_fold.csv",

    "tong_hop_ld":
        "ld_genome/tong_hop/tong_hop_cau_hinh_ld.csv",

    "trung_panel":
        "panel_ung_vien/tong_hop/tong_hop_trung_panel.csv"
}

so_dong_du_kien = {
    "diem_fold": 105,
    "diem_nst": 2310,
    "mac": 35,
    "ld": 945,
    "panel": 1890,
    "jaccard": 3780,
    "tong_hop_ld": 378,
    "trung_panel": 35
}

cac_bang = {}

for ten, duong_dan in danh_sach_file.items():
    file = thu_muc_aim / duong_dan

    df = doc_csv(file)

    kiem_tra(
        len(df) == so_dong_du_kien[ten],
        f"Sai so dong: {file.name}"
    )

    cac_bang[ten] = df


diem_fold = cac_bang["diem_fold"]
diem_nst = cac_bang["diem_nst"]
mac = cac_bang["mac"]
ld = cac_bang["ld"]
panel = cac_bang["panel"]
jaccard = cac_bang["jaccard"]
tong_hop_ld = cac_bang["tong_hop_ld"]
trung_panel = cac_bang["trung_panel"]


# 3. Kiem tra SHA256 bao cao diem AIM

so_sha_diem = 0

for duong_dan, sha in bao_cao["SHA256_dau_ra"].items():

    kiem_tra(
        tinh_sha256(goc / duong_dan) == sha,
        f"SHA256 khong khop: {duong_dan}"
    )

    so_sha_diem += 1

kiem_tra(
    so_sha_diem == 2,
    "Sai so bao cao diem AIM"
)

so_sha_checkpoint = 0

for duong_dan, sha in bao_cao["SHA256_checkpoint"].items():

    kiem_tra(
        tinh_sha256(goc / duong_dan) == sha,
        f"SHA256 checkpoint khong khop: {duong_dan}"
    )

    so_sha_checkpoint += 1

kiem_tra(
    so_sha_checkpoint == 110,
    "Sai so checkpoint diem AIM"
)


# 4. Kiem tra diem AIM tren 22 NST va 5 fold

kiem_tra_to_hop(
    diem_fold,
    ["Fold", "Phuong_phap"],
    product(cac_fold, cac_cot_diem),
    "diem_fold"
)

kiem_tra_to_hop(
    diem_nst,
    ["NST", "Fold", "Phuong_phap"],
    product(cac_nst, cac_fold, cac_cot_diem),
    "diem_nst"
)

for df in [diem_fold, diem_nst]:

    kiem_tra(
        np.isfinite(
            df[["Mean", "Max"]].to_numpy()
        ).all(),
        "Diem AIM khong huu han"
    )

    kiem_tra(
        (df["So_SNP"] > 0).all()
        and (df["Mean"] >= 0).all()
        and (df["Max"] >= df["Mean"]).all()
        and (df["So_SNP_diem_0"] >= 0).all()
        and (
            df["So_SNP_diem_0"] <= df["So_SNP"]
        ).all(),
        "Diem AIM khong hop le"
    )

    for phuong_phap, gioi_han in [
        ("GST", 1.0),
        ("In", np.log(2)),
        ("MI", np.log(3))
    ]:

        nhom = df[
            df["Phuong_phap"].str.startswith(
                phuong_phap + "_"
            )
        ]

        kiem_tra(
            (nhom["Max"] <= gioi_han + 1e-6).all(),
            f"Diem {phuong_phap} vuot gioi han"
        )


# 5. Doi chieu voi MAC5

file_mac5 = (
    du_lieu
    / "qc_genome"
    / "maf_mac"
    / "mac5_khao_sat"
    / "tong_hop_genome.json"
)

bao_cao_mac5 = doc_json(file_mac5)

so_snp_fold = {
    int(fold): int(so_snp)
    for fold, so_snp
    in bao_cao["So_SNP_theo_fold"].items()
}

so_snp_mac5 = {
    int(fold): int(so_snp)
    for fold, so_snp
    in bao_cao_mac5["So_SNP_giu_theo_fold"].items()
}

kiem_tra(
    so_snp_fold == so_snp_mac5,
    "So SNP AIM khong khop MAC5"
)

for fold in cac_fold:

    nhom_fold = diem_fold[
        diem_fold["Fold"] == fold
    ]

    kiem_tra(
        (
            nhom_fold["So_SNP"]
            == so_snp_fold[fold]
        ).all(),
        f"Sai so SNP AIM fold {fold}"
    )

    file_mac_nst = (
        du_lieu
        / "qc_genome"
        / "maf_mac"
        / f"fold{fold}_maf_mac_theo_nst.csv"
    )

    mac_nst = doc_csv(file_mac_nst)

    kiem_tra_to_hop(
        mac_nst,
        ["NST"],
        [(nst,) for nst in cac_nst],
        f"MAC theo NST fold {fold}"
    )

    doi_chieu = diem_nst[
        diem_nst["Fold"] == fold
    ].merge(
        mac_nst[["NST", "MAC_ge_5"]],
        on="NST",
        how="left",
        validate="many_to_one"
    )

    kiem_tra(
        (
            doi_chieu["So_SNP"]
            == doi_chieu["MAC_ge_5"]
        ).all(),
        f"Sai so SNP AIM theo NST fold {fold}"
    )

tong_luot_snp = sum(so_snp_fold.values())

tong_gia_tri_diem = (
    tong_luot_snp * len(cac_cot_diem)
)

kiem_tra(
    tong_luot_snp == bao_cao["Tong_luot_SNP"]
    == 138715137,
    "Sai tong luot SNP"
)

kiem_tra(
    tong_gia_tri_diem
    == bao_cao["Tong_gia_tri_diem"]
    == 2913017877,
    "Sai tong gia tri diem AIM"
)


# 6. Doi chieu thong ke theo NST va theo fold

tam = diem_nst.copy()

tam["Tong_diem"] = (
    tam["So_SNP"] * tam["Mean"]
)

tong_hop_nst = (
    tam.groupby(
        ["Fold", "Phuong_phap"],
        as_index=False
    )
    .agg(
        So_SNP=("So_SNP", "sum"),
        Tong_diem=("Tong_diem", "sum"),
        Max=("Max", "max"),
        So_SNP_diem_0=("So_SNP_diem_0", "sum")
    )
)

tong_hop_nst["Mean"] = (
    tong_hop_nst["Tong_diem"]
    / tong_hop_nst["So_SNP"]
)

doi_chieu = tong_hop_nst.merge(
    diem_fold,
    on=["Fold", "Phuong_phap"],
    suffixes=("_nst", "_fold"),
    validate="one_to_one"
)

for cot in ["So_SNP", "So_SNP_diem_0"]:

    kiem_tra(
        (
            doi_chieu[f"{cot}_nst"]
            == doi_chieu[f"{cot}_fold"]
        ).all(),
        f"Sai tong hop {cot}"
    )

for cot in ["Mean", "Max"]:

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_nst"],
        doi_chieu[f"{cot}_fold"],
        cot,
        atol=2e-6
    )


# 7. Kiem tra MAC cua tap SNP ung vien

kiem_tra_to_hop(
    mac,
    ["Fold", "Cap"],
    product(cac_fold, cac_cap),
    "MAC ung vien"
)

kiem_tra(
    (mac["MAC_0"] == 0).all()
    and (mac["MAC_1_4"] == 0).all()
    and (mac["MAC_ge_5"] == mac["So_SNP"]).all(),
    "SNP ung vien khong dat MAC5"
)


# 8. Kiem tra cac cau hinh LD

cot_ld = [
    "Fold",
    "Cap",
    "Top_pct",
    "Phuong_phap",
    "Cua_so_kb",
    "Nguong_r2"
]

to_hop_ld = [
    (fold, cap, top, pp, kb, r2)

    for fold, cap, top, pp, (kb, r2)
    in product(
        cac_fold,
        cac_cap,
        cac_top,
        cac_phuong_phap,
        cac_ld
    )
]

kiem_tra_to_hop(
    ld,
    cot_ld,
    to_hop_ld,
    "LD theo fold"
)

kiem_tra(
    (ld["Giu_union"] > 0).all()
    and (ld["Giu_top_rieng"] > 0).all()
    and (
        ld["Giu_union"] <= ld["So_SNP_union"]
    ).all()
    and (
        ld["Giu_top_rieng"]
        <= ld["So_SNP_top_rieng"]
    ).all(),
    "Sai so SNP truoc/sau LD"
)

kiem_tra(
    (
        ld[
            [
                "MAC_1_4_ban_dau",
                "Giu_MAC_1_4",
                "Giu_top_MAC_1_4"
            ]
        ] == 0
    ).all().all(),
    "Phat hien SNP MAC < 5 trong LD"
)


# 9. Kiem tra 1890 cau hinh panel

cot_panel = cot_ld + ["Chien_luoc"]

to_hop_panel = [
    to_hop + (chien_luoc,)

    for to_hop in to_hop_ld
    for chien_luoc in cac_chien_luoc
]

kiem_tra_to_hop(
    panel,
    cot_panel,
    to_hop_panel,
    "Panel theo fold"
)

kiem_tra(
    (panel["So_SNP_ban_dau"] > 0).all()
    and (panel["So_SNP_giu"] > 0).all()
    and (
        panel["So_SNP_giu"]
        <= panel["So_SNP_ban_dau"]
    ).all(),
    "Sai kich thuoc panel"
)

giam_pct = 100 * (
    panel["So_SNP_ban_dau"]
    - panel["So_SNP_giu"]
) / panel["So_SNP_ban_dau"]

kiem_tra_gan_bang(
    panel["Giam_pct"],
    giam_pct,
    "Ty le giam SNP",
    atol=1e-5
)

for chien_luoc, cot_truoc, cot_sau in [
    ("Union", "So_SNP_union", "Giu_union"),

    (
        "Top_rieng",
        "So_SNP_top_rieng",
        "Giu_top_rieng"
    )
]:

    doi_chieu = panel[
        panel["Chien_luoc"] == chien_luoc
    ].merge(
        ld[cot_ld + [cot_truoc, cot_sau]],
        on=cot_ld,
        validate="one_to_one"
    )

    kiem_tra(
        (
            doi_chieu["So_SNP_ban_dau"]
            == doi_chieu[cot_truoc]
        ).all()
        and (
            doi_chieu["So_SNP_giu"]
            == doi_chieu[cot_sau]
        ).all(),
        f"Panel khong khop LD: {chien_luoc}"
    )


# 10. Kiem tra Jaccard giua cac fold

cot_cau_hinh = [
    "Cap",
    "Top_pct",
    "Phuong_phap",
    "Cua_so_kb",
    "Nguong_r2",
    "Chien_luoc"
]

to_hop_cau_hinh = [
    (cap, top, pp, kb, r2, chien_luoc)

    for cap, top, pp, (kb, r2), chien_luoc
    in product(
        cac_cap,
        cac_top,
        cac_phuong_phap,
        cac_ld,
        cac_chien_luoc
    )
]

cac_cap_fold = list(
    combinations(cac_fold, 2)
)

to_hop_jaccard = [
    cau_hinh + cap_fold

    for cau_hinh in to_hop_cau_hinh
    for cap_fold in cac_cap_fold
]

kiem_tra_to_hop(
    jaccard,
    cot_cau_hinh + ["Fold_A", "Fold_B"],
    to_hop_jaccard,
    "Jaccard"
)

for giai_doan in ["truoc", "sau"]:

    giao = jaccard[f"Giao_{giai_doan}"]
    hop = jaccard[f"Hop_{giai_doan}"]

    kiem_tra(
        (hop > 0).all()
        and (giao >= 0).all()
        and (giao <= hop).all(),
        "Sai kich thuoc giao/hop"
    )

    kiem_tra_gan_bang(
        jaccard[f"Jaccard_{giai_doan}"],
        giao / hop,
        f"Jaccard {giai_doan}",
        atol=1e-6
    )


# 11. Doi chieu bang tong hop 378 cau hinh

kiem_tra_to_hop(
    tong_hop_ld,
    cot_cau_hinh,
    to_hop_cau_hinh,
    "Tong hop LD"
)

kiem_tra(
    (tong_hop_ld["So_fold"] == 5).all()
    and (tong_hop_ld["So_cap_fold"] == 10).all(),
    "Sai so fold hoac cap fold"
)

tinh_lai_ld = (
    panel.groupby(
        cot_cau_hinh,
        as_index=False
    )
    .agg(
        SNP_ban_dau_mean=("So_SNP_ban_dau", "mean"),
        SNP_giu_mean=("So_SNP_giu", "mean"),
        SNP_giu_min=("So_SNP_giu", "min"),
        SNP_giu_max=("So_SNP_giu", "max"),
        SNP_giu_std=("So_SNP_giu", "std"),
        Giam_pct_mean=("Giam_pct", "mean")
    )
)

tinh_lai_jaccard = (
    jaccard.groupby(
        cot_cau_hinh,
        as_index=False
    )
    .agg(
        Jaccard_truoc_mean=("Jaccard_truoc", "mean"),
        Jaccard_sau_mean=("Jaccard_sau", "mean"),
        Jaccard_sau_min=("Jaccard_sau", "min"),
        Jaccard_sau_max=("Jaccard_sau", "max")
    )
)

tinh_lai = tinh_lai_ld.merge(
    tinh_lai_jaccard,
    on=cot_cau_hinh,
    validate="one_to_one"
)

tinh_lai["Delta_Jaccard"] = (
    tinh_lai["Jaccard_sau_mean"]
    - tinh_lai["Jaccard_truoc_mean"]
)

doi_chieu = tinh_lai.merge(
    tong_hop_ld,
    on=cot_cau_hinh,
    suffixes=("_tinh_lai", "_nguon"),
    validate="one_to_one"
)

for cot in tinh_lai.columns:

    if cot in cot_cau_hinh:
        continue

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_tinh_lai"],
        doi_chieu[f"{cot}_nguon"],
        cot,
        atol=2e-5
    )


# 12. Kiem tra trung panel

kiem_tra_to_hop(
    trung_panel,
    ["Fold", "Cap"],
    product(cac_fold, cac_cap),
    "Trung panel"
)

kiem_tra(
    (trung_panel["So_cau_hinh"] == 54).all()
    and (trung_panel["So_mang_thu_hang"] == 27).all()
    and (
        trung_panel["So_panel_day_du_khac_nhau"] == 54
    ).all()
    and (
        trung_panel["So_cau_hinh_trung_day_du"] == 0
    ).all()
    and (
        trung_panel["So_cap_trung_day_du"] == 0
    ).all(),
    "Phat hien cau hinh panel trung"
)

kiem_tra(
    (trung_panel["So_cap_so_sanh"] == 1431).all()
    and (
        trung_panel["So_cap_co_tien_to_chung"]
        <= trung_panel["So_cap_so_sanh"]
    ).all(),
    "Sai thong ke so sanh panel"
)

doi_chieu = trung_panel.merge(
    mac[["Fold", "Cap", "So_SNP"]],
    on=["Fold", "Cap"],
    validate="one_to_one"
)

kiem_tra(
    (
        doi_chieu["So_SNP_ung_vien"]
        == doi_chieu["So_SNP"]
    ).all(),
    "Sai so SNP ung vien"
)


# 13. Tong hop diem AIM qua 5 fold

cac_dong = []

for cap in cac_cap:

    for pp in cac_phuong_phap:

        nhom = diem_fold[
            diem_fold["Phuong_phap"]
            == f"{pp}_{cap}"
        ]

        cac_dong.append({
            "Cap": cap,
            "Phuong_phap": pp,
            "So_fold": len(nhom),

            "SNP_mean":
                nhom["So_SNP"].mean(),

            "SNP_min":
                nhom["So_SNP"].min(),

            "SNP_max":
                nhom["So_SNP"].max(),

            "Tong_luot_SNP":
                nhom["So_SNP"].sum(),

            "Mean_5_fold":
                nhom["Mean"].mean(),

            "Std_5_fold":
                nhom["Mean"].std(ddof=1),

            "Mean_co_trong_so":
                np.average(
                    nhom["Mean"],
                    weights=nhom["So_SNP"]
                ),

            "Max_5_fold":
                nhom["Max"].max(),

            "Tong_luot_SNP_diem_0":
                nhom["So_SNP_diem_0"].sum()
        })

tong_hop_diem = pd.DataFrame(cac_dong)

kiem_tra(
    len(tong_hop_diem) == 21,
    "Sai so dong tong hop diem"
)


# 14. Tong hop quy mo thuc nghiem

quy_mo = pd.DataFrame(
    [
        ("So_NST", len(cac_nst)),
        ("So_fold", len(cac_fold)),
        ("So_cap", len(cac_cap)),
        ("So_phuong_phap_AIM", len(cac_phuong_phap)),
        ("So_cot_diem_AIM", len(cac_cot_diem)),
        ("So_to_hop_NST_fold", 110),
        ("Tong_luot_SNP_tinh_diem", tong_luot_snp),
        ("Tong_gia_tri_diem_AIM", tong_gia_tri_diem),

        (
            "SNP_MAC5_mean",
            np.mean(list(so_snp_fold.values()))
        ),

        ("So_nguong_top", len(cac_top)),
        ("So_cau_hinh_LD", len(cac_ld)),
        ("So_chien_luoc_LD", len(cac_chien_luoc)),
        ("So_to_hop_MAC_ung_vien", len(mac)),

        (
            "Tong_luot_SNP_ung_vien",
            trung_panel["So_SNP_ung_vien"].sum()
        ),

        ("So_to_hop_LD", len(ld)),
        ("So_panel_theo_fold", len(panel)),
        ("So_cau_hinh_tong_hop", len(tong_hop_ld)),
        ("So_so_sanh_Jaccard", len(jaccard)),

        (
            "So_panel_day_du_khac_nhau",
            trung_panel[
                "So_panel_day_du_khac_nhau"
            ].sum()
        ),

        (
            "So_cau_hinh_trung_day_du",
            trung_panel[
                "So_cau_hinh_trung_day_du"
            ].sum()
        ),

        (
            "So_cap_co_tien_to_chung",
            trung_panel[
                "So_cap_co_tien_to_chung"
            ].sum()
        ),

        (
            "So_cap_so_sanh_panel",
            trung_panel["So_cap_so_sanh"].sum()
        ),

        (
            "Dung_luong_mang_diem_GiB",
            bao_cao["Dung_luong_byte"] / 1024**3
        )
    ],
    columns=["Chi_tieu", "Gia_tri"]
)


# 15. Xuat ket qua

ket_qua.mkdir(parents=True, exist_ok=True)

thu_muc_script.mkdir(
    parents=True,
    exist_ok=True
)

so_file_sao_chep = 0

for duong_dan in danh_sach_file.values():

    nguon = thu_muc_aim / duong_dan

    dich = ket_qua / nguon.name

    shutil.copy2(nguon, dich)

    kiem_tra(
        tinh_sha256(nguon) == tinh_sha256(dich),
        f"Sao chep khong khop: {nguon.name}"
    )

    so_file_sao_chep += 1

quy_mo.to_csv(
    ket_qua / "tong_hop_quy_mo_aim.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)

tong_hop_diem.to_csv(
    ket_qua / "tong_hop_diem_5_fold.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.9f"
)


# 16. README

readme = """# 07. AIM Selection

## Phạm vi

Tổng hợp kết quả lựa chọn AIM-SNP trên 22 nhiễm sắc thể,
5 fold và 7 cấp phân loại.

Ba phương pháp tính điểm: GST, In và MI.

Các ngưỡng Top: 0,1%, 0,5% và 1%.

Các cấu hình LD:

- 100 kb, r² = 0,8.
- 500 kb, r² = 0,5.
- 500 kb, r² = 0,2.

Hai chiến lược: Union và Top_rieng.

## Danh sách bảng

| File | Nội dung | Số dòng |
|---|---|---:|
| tong_hop_diem_theo_fold.csv | Điểm AIM theo fold | 105 |
| tong_hop_diem_theo_nst.csv | Điểm AIM theo NST và fold | 2310 |
| mac_theo_fold.csv | Kiểm tra MAC của SNP ứng viên | 35 |
| ld_theo_fold.csv | Kết quả LD theo fold | 945 |
| cau_hinh_panel_theo_fold.csv | Cấu hình panel theo fold | 1890 |
| jaccard_giua_fold.csv | Độ ổn định giữa các fold | 3780 |
| tong_hop_cau_hinh_ld.csv | Tổng hợp cấu hình LD | 378 |
| tong_hop_trung_panel.csv | Kiểm tra trùng panel | 35 |
| tong_hop_quy_mo_aim.csv | Quy mô thực nghiệm | 23 |
| tong_hop_diem_5_fold.csv | Tổng hợp điểm qua 5 fold | 21 |

## Lưu ý

- Tính điểm AIM và lựa chọn SNP sử dụng dữ liệu training
  tương ứng của từng fold.
- Không sử dụng tập Test.
- Tổng lượt SNP không phải số SNP duy nhất trên genome.
- Điểm trung bình và độ lệch chuẩn qua 5 fold là thống kê
  mô tả, không phải khoảng tin cậy.
- GST, In và MI có thang đo khác nhau.
  Không lựa chọn phương pháp chỉ dựa vào độ lớn của điểm.
- Không sử dụng giao hoặc hợp SNP giữa các fold
  làm panel chung để đánh giá cross-validation.
- Các cấu hình panel được lưu để minh chứng quá trình khảo sát,
  chưa phải panel tối ưu cuối cùng.
- Không đưa các mảng điểm AIM, genotype và danh sách SNP
  dung lượng lớn lên GitHub.
- Script tổng hợp được chạy từ dự án gốc có đầy đủ dữ liệu.
  Bản GitHub chỉ chứa mã nguồn và kết quả chọn lọc.
- Tám bảng nguồn được sao chép nguyên trạng.
  Hai bảng còn lại được tổng hợp từ kết quả đã có.
"""

(ket_qua / "README.md").write_text(
    readme,
    encoding="utf-8"
)

shutil.copy2(
    Path(__file__),
    thu_muc_script / Path(__file__).name
)


# 17. Bao cao

print("SHA256 khoa AIM: OK")

print(f"SHA256 bao cao diem: {so_sha_diem}/2 OK")

print(
    f"SHA256 checkpoint diem: "
    f"{so_sha_checkpoint}/110 OK"
)

print("Diem AIM: 22 NST x 5 fold x 21 cot")

print(f"Tong luot SNP: {tong_luot_snp:,}")

print(f"Tong gia tri diem: {tong_gia_tri_diem:,}")

print(f"MAC ung vien: {len(mac)}/35 OK")

print(f"LD theo fold: {len(ld)}/945 OK")

print(f"Panel theo fold: {len(panel)}/1890 OK")

print(f"Jaccard: {len(jaccard)}/3780 OK")

print(
    f"Tong hop LD: "
    f"{len(tong_hop_ld)}/378 OK"
)

print(
    "Cau hinh trung day du:",
    trung_panel["So_cau_hinh_trung_day_du"].sum()
)

print(
    "Cap co tien to chung:",
    trung_panel["So_cap_co_tien_to_chung"].sum()
)

print(
    f"SHA256 sao chep: "
    f"{so_file_sao_chep}/8 OK"
)

print("So bang da xuat: 10")

print(f"Ket qua: {ket_qua}")

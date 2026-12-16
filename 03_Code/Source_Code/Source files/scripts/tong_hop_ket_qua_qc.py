"""
Tong hop ket qua Quality Control de cong bo GitHub.

Cong thuc:

    N_sau = N_truoc - N_loai

    R_giu = N_sau / N_truoc * 100

    R_loai = N_loai / N_truoc * 100

    N_MAC5(f) = sum(N_MAC5(c, f), c = 1..22)

    N_MAC5_mean = sum(N_MAC5(f), f = 1..5) / 5

    MAC = min(AC_REF, AC_ALT)

Trong do:
    c: nhiem sac the thuong, tu 1 den 22.
    f: fold, tu 1 den 5.
    N_truoc: so SNP truoc khi loc.
    N_sau: so SNP sau khi loc.
    N_loai: so SNP bi loai.
    R_giu: ty le SNP duoc giu lai (%).
    R_loai: ty le SNP bi loai (%).
    AC_REF, AC_ALT: so ban sao allele REF va ALT.
    N_MAC5(c, f): so SNP co MAC >= 5 tai NST c, fold f.

Phuong phap:
    - Tong hop 22 bao cao QC cau truc.
    - Gop bang MAF/MAC cua 5 fold.
    - Doi chieu ket qua MAC voi bao cao da kiem chung.
    - Giu bao cao missingness tren toan Training.
    - Giu rieng ket qua Pilot Study chr22, fold 1.
    - Kiem tra SHA256 cua cac bang do on dinh MAC.

Gia dinh:
    - Du lieu QC goc da hoan thanh.
    - MAC duoc tinh rieng tren Training cua tung fold.
    - Khong lay giao hoac hop SNP giua cac fold
      lam bo loc chung.
    - Khong chay lai QC va khong su dung genotype Test.
    - Pilot Study khong dai dien cho toan genome.
"""

from pathlib import Path
import json
import shutil
import hashlib

import pandas as pd


goc = Path(__file__).resolve().parents[1]

qc = goc / "data/processed/qc_genome"

source_code = (
    goc.parent
    / "BGA_GitHub"
    / "03_Code"
    / "Source_Code"
)

dich = source_code / "Results/06_Quality_Control"

pilot = dich / "Pilot_Study"

cac_nst = set(range(1, 23))

cac_fold = set(range(1, 6))


def doc_json(file):

    with file.open(encoding="utf-8-sig") as f:
        return json.load(f)


def ghi_csv(df, file):

    df.to_csv(
        file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f"
    )


def tinh_sha256(file):

    with file.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def kiem_tra(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


kiem_tra(
    source_code.is_dir(),
    "Chua tao bo ho so GitHub"
)


# 1. Tong hop QC cau truc

file_khoa = (
    goc / "data/processed/splits"
    / "khoa_thiet_ke_truoc_qc_genome.json"
)

khoa = doc_json(file_khoa)["QC_cau_truc"]

kiem_tra(
    khoa["Trang_thai"] == "DA_CO_DINH",
    "QC cau truc chua duoc co dinh"
)

kiem_tra(
    khoa["Phuong_an"] == 2
    and set(khoa["Nhom_giu"]) == {"A", "B1"}
    and set(khoa["Nhom_loai"]) == {"C"}
    and set(khoa["Nhom_khong_phat_sinh"]) == {"B2"},
    "Quy tac QC cau truc khong khop"
)

cac_dong = []

for nst in sorted(cac_nst):

    file = qc / "cau_truc" / f"chr{nst}_kiem_ke.json"

    duong_dan = file.relative_to(goc).as_posix()

    kiem_tra(
        tinh_sha256(file)
        == khoa["SHA256_bao_cao_NST"][duong_dan],
        f"SHA256 khong khop: chr{nst}"
    )

    kq = doc_json(file)

    kiem_tra(
        kq["NST"] == nst,
        f"Sai NST: {file}"
    )

    truoc = kq["Tong_SNP_PVAR"]

    nhan = kq["So_SNP_theo_nhan"]

    de_xuat_loai = kq["SNP_de_xuat_loai"]

    loai = sum(
        nhan[n]
        for n in khoa["Nhom_loai"]
    )

    sau = sum(
        nhan[n]
        for n in khoa["Nhom_giu"]
    )

    kiem_tra(
        sum(nhan.values()) == truoc,
        f"Sai tong SNP theo nhan: chr{nst}"
    )

    kiem_tra(
        nhan["B2"] == 0,
        f"Phat sinh nhom B2: chr{nst}"
    )

    kiem_tra(
        de_xuat_loai
        == nhan["B1"] + nhan["B2"] + nhan["C"],
        f"Sai so SNP de xuat loai: chr{nst}"
    )

    kiem_tra(
        sau + loai == truoc,
        f"Sai so SNP sau QC: chr{nst}"
    )

    kiem_tra(
        kq["Duplicate_SNP"] == 0
        and kq["Duplicate_PVAR"] == 0,
        f"Phat sinh SNP trung lap: chr{nst}"
    )

    dong = {
        "NST": nst,
        "Tong_record_VCF": kq["Tong_record_VCF"],
        "Tong_locus_VCF": kq["Tong_locus_VCF"],
        "SNP_truoc_QC": truoc,
        "SNP_A": nhan["A"],
        "SNP_B1": nhan["B1"],
        "SNP_B2": nhan["B2"],
        "SNP_C": nhan["C"],
        "Duplicate_SNP": kq["Duplicate_SNP"],
        "Duplicate_PVAR": kq["Duplicate_PVAR"],
        "SNP_de_xuat_loai": de_xuat_loai,
        "SNP_loai_thuc_te": loai,
        "SNP_sau_QC_du_kien": sau,
        "SNP_B1_giu_lai": nhan["B1"],
        "Ty_le_de_xuat_loai_pct": (
            de_xuat_loai / truoc * 100
        ),
        "Ty_le_loai_pct": loai / truoc * 100,
        "Ty_le_giu_pct": sau / truoc * 100
    }

    cac_dong.append(dong)


cau_truc = pd.DataFrame(cac_dong)

tong_truoc = int(
    cau_truc["SNP_truoc_QC"].sum()
)

tong_de_xuat_loai = int(
    cau_truc["SNP_de_xuat_loai"].sum()
)

tong_loai = int(
    cau_truc["SNP_loai_thuc_te"].sum()
)

tong_sau = int(
    cau_truc["SNP_sau_QC_du_kien"].sum()
)

tong_b1 = int(
    cau_truc["SNP_B1_giu_lai"].sum()
)

kiem_tra(
    tong_truoc == khoa["So_SNP_ban_dau"],
    "Tong SNP truoc QC khong khop"
)

kiem_tra(
    tong_loai == khoa["So_SNP_loai"],
    "Tong SNP loai thuc te khong khop"
)

kiem_tra(
    tong_sau == khoa["So_SNP_giu"],
    "Tong SNP sau QC cau truc khong khop"
)

kiem_tra(
    tong_truoc - tong_loai == tong_sau,
    "Sai tong SNP sau QC"
)

kiem_tra(
    tong_de_xuat_loai - tong_loai == tong_b1,
    "Sai so SNP B1 duoc giu lai"
)

file_tong_hop = (
    qc / "cau_truc/tong_hop_cau_truc_genome.json"
)

duong_dan = file_tong_hop.relative_to(goc).as_posix()

kiem_tra(
    tinh_sha256(file_tong_hop)
    == khoa["SHA256_file"][duong_dan],
    "SHA256 bao cao cau truc genome khong khop"
)

tong_hop_cau_truc = doc_json(file_tong_hop)

kiem_tra(
    tong_de_xuat_loai
    == tong_hop_cau_truc["SNP_de_xuat_loai"],
    "Tong SNP de xuat loai khong khop"
)

for nhan in ["A", "B1", "B2", "C"]:

    kiem_tra(
        int(cau_truc[f"SNP_{nhan}"].sum())
        == tong_hop_cau_truc["So_SNP_theo_nhan"][nhan],
        f"Tong SNP nhom {nhan} khong khop"
    )

# 2. Tong hop MAF/MAC cua 22 NST va 5 fold

cac_bang = []

cac_cot_mac = [
    "Tong_SNP",
    "Monomorphic",
    "Singleton",
    "Doubleton",
    "MAC_ge_1",
    "MAC_ge_2",
    "MAC_ge_5",
    "MAC_ge_10",
    "MAC_ge_20",
    "MAC_ge_50"
]

for fold in sorted(cac_fold):

    file = (
        qc / "maf_mac"
        / f"fold{fold}_maf_mac_theo_nst.csv"
    )

    df = pd.read_csv(file)

    kiem_tra(
        len(df) == 22
        and set(df["NST"]) == cac_nst,
        f"Khong du 22 NST: fold{fold}"
    )

    for cot in cac_cot_mac:

        kiem_tra(
            (df[cot] >= 0).all()
            and (df[cot] % 1 == 0).all(),
            f"Sai so dem: fold{fold}, {cot}"
        )

    kiem_tra(
        (
            df["Tong_SNP"] - df["Monomorphic"]
            == df["MAC_ge_1"]
        ).all(),
        f"Sai MAC >= 1: fold{fold}"
    )

    kiem_tra(
        (
            df["MAC_ge_1"] - df["Singleton"]
            == df["MAC_ge_2"]
        ).all(),
        f"Sai MAC >= 2: fold{fold}"
    )

    cac_nguong = [
        "Tong_SNP",
        "MAC_ge_1",
        "MAC_ge_2",
        "MAC_ge_5",
        "MAC_ge_10",
        "MAC_ge_20",
        "MAC_ge_50"
    ]

    for a, b in zip(
        cac_nguong[:-1],
        cac_nguong[1:]
    ):

        kiem_tra(
            (df[a] >= df[b]).all(),
            f"Sai thu tu MAC: fold{fold}, {a}, {b}"
        )

    df.insert(1, "Fold", fold)

    cac_bang.append(df)


mac = pd.concat(
    cac_bang,
    ignore_index=True
)

mac = mac.sort_values(
    ["NST", "Fold"]
).reset_index(drop=True)

kiem_tra(
    len(mac) == 110,
    "Khong du 110 to hop NST-Fold"
)

kiem_tra(
    not mac.duplicated(["NST", "Fold"]).any(),
    "Trung to hop NST-Fold"
)


# 3. Doi chieu QC cau truc voi dau vao MAC

doi_chieu = mac.merge(
    cau_truc[["NST", "SNP_sau_QC_du_kien"]],
    on="NST",
    validate="many_to_one"
)

kiem_tra(
    (
        doi_chieu["Tong_SNP"]
        == doi_chieu["SNP_sau_QC_du_kien"]
    ).all(),
    "Dau vao MAC khong khop QC cau truc"
)

cau_truc = cau_truc.rename(
    columns={
        "SNP_sau_QC_du_kien": "SNP_sau_QC"
    }
)

mac["SNP_loai_MAC5"] = (
    mac["Tong_SNP"] - mac["MAC_ge_5"]
)

mac["Ty_le_giu_MAC5_pct"] = (
    mac["MAC_ge_5"]
    / mac["Tong_SNP"]
    * 100
)


# 4. Tong hop theo fold

mac_fold = (
    mac.groupby("Fold", as_index=False)[cac_cot_mac]
    .sum()
)

mac_fold["SNP_loai_MAC5"] = (
    mac_fold["Tong_SNP"] - mac_fold["MAC_ge_5"]
)

mac_fold["Ty_le_giu_MAC5_pct"] = (
    mac_fold["MAC_ge_5"]
    / mac_fold["Tong_SNP"]
    * 100
)


# 5. Doi chieu bao cao MAC5 da kiem chung

thu_muc_mac5 = qc / "maf_mac/mac5_khao_sat"

khoa_mac = doc_json(
    thu_muc_mac5 / "tong_hop_genome.json"
)

kiem_tra(
    khoa_mac["Trang_thai"] == "DA_KIEM_CHUNG",
    "MAC5 chua duoc kiem chung"
)

kiem_tra(
    khoa_mac["Nguong_MAC"] == 5
    and khoa_mac["So_NST"] == 22
    and khoa_mac["Tong_SNP"] == tong_sau,
    "Cau hinh MAC5 khong khop"
)

for _, dong in mac_fold.iterrows():

    fold = int(dong["Fold"])

    so_snp = int(dong["MAC_ge_5"])

    kiem_tra(
        int(dong["Tong_SNP"]) == tong_sau,
        f"Sai tong SNP dau vao fold{fold}"
    )

    kiem_tra(
        so_snp == khoa_mac["So_SNP_giu_theo_fold"][str(fold)],
        f"MAC5 khong khop fold{fold}"
    )


# 6. Missingness toan Training

file_missing = (
    qc / "missingness/toan_train"
    / "missingness_theo_nst.csv"
)

missing = pd.read_csv(file_missing)

kiem_tra(
    len(missing) == 22,
    "Bao cao missingness khong du 22 dong"
)


# 7. Tong hop qua trinh loc SNP

cac_giai_doan = [
    {
        "Giai_doan": "Dau vao QC",
        "Fold": "All",
        "SNP_truoc": tong_truoc,
        "SNP_sau": tong_truoc,
        "SNP_loai": 0,
        "Ty_le_giu_pct": 100
    },
    {
        "Giai_doan": "QC cau truc",
        "Fold": "All",
        "SNP_truoc": tong_truoc,
        "SNP_sau": tong_sau,
        "SNP_loai": tong_loai,
        "Ty_le_giu_pct": tong_sau / tong_truoc * 100
    }
]

for _, dong in mac_fold.iterrows():

    truoc = int(dong["Tong_SNP"])
    sau = int(dong["MAC_ge_5"])

    cac_giai_doan.append({
        "Giai_doan": "MAC >= 5",
        "Fold": int(dong["Fold"]),
        "SNP_truoc": truoc,
        "SNP_sau": sau,
        "SNP_loai": truoc - sau,
        "Ty_le_giu_pct": sau / truoc * 100
    })

qua_trinh = pd.DataFrame(cac_giai_doan)


# 8. Kiem tra bang do on dinh MAC

cac_file_on_dinh = [
    "jaccard_genome.csv",
    "do_on_dinh_genome.csv"
]

for ten in cac_file_on_dinh:

    file = thu_muc_mac5 / ten

    duong_dan = file.relative_to(goc).as_posix()

    kiem_tra(
        tinh_sha256(file)
        == khoa_mac["SHA256_dau_ra"][duong_dan],
        f"SHA256 khong khop: {ten}"
    )


# 9. Pilot Study

gia_dinh = (
    qc / "maf_mac/theo_gia_dinh/chr22_fold1"
)

population = (
    qc / "maf_mac/theo_population/chr22_fold1"
)

cac_file_pilot = [
    gia_dinh / "thong_ke_mac_gia_dinh.csv",
    population / "phan_bo_mau_population.csv",
    population / "so_sanh_phan_bo_mac.csv",
    population / "thong_ke_maf_population.csv"
]

for file in cac_file_pilot:

    kiem_tra(
        file.is_file(),
        f"Thieu file Pilot Study: {file}"
    )


# 10. Xuat ket qua

dich.mkdir(parents=True, exist_ok=True)
pilot.mkdir(parents=True, exist_ok=True)

ghi_csv(
    cau_truc,
    dich / "tong_hop_cau_truc_22_nst.csv"
)

ghi_csv(
    mac,
    dich / "tong_hop_mac_22_nst_5_fold.csv"
)

ghi_csv(
    mac_fold,
    dich / "tong_hop_mac_5_fold.csv"
)

ghi_csv(
    qua_trinh,
    dich / "tong_hop_qua_trinh_loc_snp.csv"
)

shutil.copy2(
    file_missing,
    dich / "tong_hop_missingness_22_nst.csv"
)

for ten in cac_file_on_dinh:

    shutil.copy2(
        thu_muc_mac5 / ten,
        dich / ten
    )

for file in cac_file_pilot:

    shutil.copy2(
        file,
        pilot / file.name
    )

(pilot / "README.md").write_text(
    "# Pilot Study\n\n"
    "- Chromosome: 22\n"
    "- Fold: 1\n"
    "- Dataset: Fold 1 Training\n"
    "- Purpose: MAC and population MAF exploration.\n"
    "- Scope: Not a whole-genome analysis.\n",
    encoding="utf-8"
)


# 11. Luu source code tong hop

file_script = (
    source_code
    / "Source files/scripts"
    / Path(__file__).name
)

shutil.copy2(
    Path(__file__),
    file_script
)


# 12. Ket qua

print(f"QC cau truc: {len(cau_truc)}/22 NST")

print(f"Missingness: {len(missing)}/22 dong")

print(f"MAF/MAC: {len(mac)}/110 to hop")

print(f"SNP truoc QC: {tong_truoc:,}")
print("SHA256 bao cao cau truc: 22/22 OK")
print(f"SNP de xuat loai: {tong_de_xuat_loai:,}")
print(f"SNP B1 giu lai: {tong_b1:,}")
print(f"SNP loai thuc te: {tong_loai:,}")
print(f"SNP sau QC: {tong_sau:,}")

print(
    mac_fold[
        ["Fold", "MAC_ge_5", "Ty_le_giu_MAC5_pct"]
    ].to_string(index=False)
)

print(
    f"MAC5 trung binh: "
    f"{mac_fold['MAC_ge_5'].mean():,.2f}"
)

print("Doi chieu MAC5: 5/5 OK")
print("SHA256 bang do on dinh: 2/2 OK")
print(f"Pilot Study: {len(cac_file_pilot)} bang")
print(f"Ket qua: {dich}")
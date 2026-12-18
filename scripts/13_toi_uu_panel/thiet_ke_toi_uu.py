"""
- Thiet ke va kiem chung baseline toi uu panel AIM-SNP.

1. Muc tieu:
- Kiem chung file khoa thiet ke, QC, AIM va ML Benchmark.
- Kiem chung Train/Test va Cross-validation.
- Tong hop baseline cua 4 model tren 7 cap phan loai.
- Kiem tra khong gian panel ung vien tu Phan 7.
- Xay dung protocol toi uu cho Phan 9.

2. Cong thuc:

Macro F1:
    F1_macro = (1/C) * sum(F1_i)

    F1_i = 2 * Precision_i * Recall_i
           / (Precision_i + Recall_i)

Macro F1 trung binh 5 fold:
    F_cap = (1/5) * sum(F_cap_fold)

Macro F1 trung binh 7 cap:
    F_overall = (1/7) * sum(F_cap)

Do lech chuan Macro F1:
    SD = sqrt(sum((F_fold - F_mean)^2) / (n - 1))

Minor Allele Count:
    MAC = min(AC, 2*N - AC)

Minor Allele Frequency:
    MAF = MAC / (2*N)

Linkage Disequilibrium:
    r2 = Cov(X, Y)^2 / (Var(X) * Var(Y))

Jaccard:
    J(A, B) = |A giao B| / |A hop B|

Thoi gian:
    T = T_train + T_predict

So cau hinh ML Benchmark:
    4 model * 7 cap * 6 panel = 168

So cau hinh panel ung vien:
    5 fold * 7 cap * 3 AIM * 3 Top
    * 3 LD * 2 chien luoc = 1890

Trong do:
- C: so lop phan loai.
- n: so fold, n = 5.
- N: so ca the co genotype luong boi hop le.
- AC: so ban sao allele ALT.
- X, Y: vector genotype dosage cua hai SNP.
- A, B: hai tap SNP.
- k: so SNP trong panel.
- T: tong thoi gian train va predict.

3. Phuong phap:
- Doi chieu SHA256 voi cac checkpoint da khoa.
- Kiem tra tinh nhat quan cua thiet ke va QC.
- Kiem tra SampleID va FamilyGroupFinal.
- Kiem tra du cac to hop ML Benchmark.
- Giu lai tat ca baseline dong hang.
- Tong hop Macro F1 trung binh deu cua 7 cap.
- Kiem tra file panel ung vien va genotype baseline.
- Xay dung protocol toi uu.

4. Gia dinh:
- Tat ca 7 cap co trong so bang nhau.
- Chi su dung 4 model KNN, NB, DT, XGB.
- Chon mot huong xay dung panel thong nhat.
- Cho phep danh sach SNP va k khac nhau theo cap.
- Khong gioi han khong gian ung vien boi baseline.
- Khong su dung Test trong Phan 9.
- CV hien tai la Development CV.
- Nested CV toan pipeline can tinh lai cac buoc
  phu thuoc mau trong Inner Training.
- Chua co dinh k, Jaccard va thoi gian toi uu.

5. Dau ra:
- Cac bang kiem chung du lieu.
- Cac bang baseline.
- Manifest SHA256.
- Protocol thiet ke Phan 9.
- Bao cao Markdown.

Script khong huan luyen model, khong doc genotype Test,
khong sua file khoa va khong sua du lieu nguon.
"""

from pathlib import Path
from itertools import product
import hashlib
import json
import re

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

du_lieu = goc / "data" / "processed"
splits = du_lieu / "splits"
aim = du_lieu / "aim_selection"
ml_root = du_lieu / "ml_benchmark"

thu_muc_ra = du_lieu / "phase9" / "00_thiet_ke"
thu_muc_bao_cao = goc / "reports" / "phase9"

cac_cap = ["5", "26", "AFR", "AMR", "EAS", "EUR", "SAS"]
cac_fold = [1, 2, 3, 4, 5]
cac_model = ["KNN", "NB", "DT", "XGB"]

panel_tham_chieu = ["Gabara5", "Kidd55", "Seldin128"]
panel_aim = ["GST", "In", "MI"]

cac_panel = panel_tham_chieu + panel_aim

so_lop_theo_cap = {
    "5": 5,
    "26": 26,
    "AFR": 7,
    "AMR": 4,
    "EAS": 5,
    "EUR": 5,
    "SAS": 5,
}

file_khoa = {
    "QC": (
        splits / "khoa_thiet_ke_thuc_nghiem.json",
        "cd9e90428714d5c5bd05b2d43532e977b93fb65bc5a0fa727747ccba60858546",
    ),
    "AIM": (
        aim / "khoa_aim_selection.json",
        "332bc3c67d365be826a621e59897c93267abdde52eda803f3c803de12ee8471f",
    ),
    "ML": (
        ml_root / "khoa_ml_benchmark.json",
        "fcb90cc45726aaf4c74df9dd229f7ff9e5ed68737563c13e4a0f3bbe2ce538a9",
    ),
}

sha_da_kiem_tra = {}


def yeu_cau(dieu_kien, thong_bao):
    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(duong_dan):
    duong_dan = Path(duong_dan)

    yeu_cau(
        duong_dan.is_file(),
        f"Thieu file: {duong_dan}",
    )

    sha = hashlib.sha256()

    with duong_dan.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            sha.update(block)

    return sha.hexdigest()


def kiem_tra_sha256(duong_dan, sha_mong_doi):
    duong_dan = Path(duong_dan).resolve()

    if duong_dan not in sha_da_kiem_tra:
        sha_da_kiem_tra[duong_dan] = tinh_sha256(
            duong_dan
        )

    sha_thuc_te = sha_da_kiem_tra[duong_dan]

    yeu_cau(
        sha_thuc_te.lower() == sha_mong_doi.lower(),
        f"SHA256 khong khop: {duong_dan}\n"
        f"Mong doi: {sha_mong_doi}\n"
        f"Thuc te: {sha_thuc_te}",
    )

    return sha_thuc_te


def doc_json(duong_dan):
    with Path(duong_dan).open(
        "r", encoding="utf-8-sig"
    ) as f:
        return json.load(f)


def luu_json(duong_dan, noi_dung):
    with Path(duong_dan).open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            noi_dung,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def doc_csv(duong_dan, cot_chuoi=None):
    return pd.read_csv(
        duong_dan,
        dtype=cot_chuoi,
        encoding="utf-8-sig",
    )


def luu_csv(df, ten_file):
    df.to_csv(
        thu_muc_ra / ten_file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.12g",
    )


def doc_danh_sach_mau(duong_dan):
    danh_sach = [
        dong.strip()
        for dong in Path(duong_dan).read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if dong.strip()
    ]

    yeu_cau(
        len(danh_sach) == len(set(danh_sach)),
        f"Trung SampleID: {duong_dan}",
    )

    return set(danh_sach)


def kiem_tra_file_khoa():
    ket_qua = {}
    noi_dung = {}

    for ten, (duong_dan, sha_goc) in file_khoa.items():

        sha = kiem_tra_sha256(
            duong_dan,
            sha_goc,
        )

        noi_dung[ten] = doc_json(duong_dan)

        ket_qua[ten] = {
            "Duong_dan": duong_dan.relative_to(
                goc
            ).as_posix(),
            "SHA256": sha,
            "Trang_thai": "OK",
        }

    return ket_qua, noi_dung


def kiem_tra_nhom_sha(
    danh_sach_sha,
    thu_muc_goc=goc,
):
    for ten, sha in danh_sach_sha.items():
        kiem_tra_sha256(
            thu_muc_goc / ten,
            sha,
        )

    return len(danh_sach_sha)


def kiem_tra_qc(khoa):
    yeu_cau(
        khoa["Trang_thai"] == "DA_CO_DINH",
        "Thiet ke chua duoc khoa",
    )

    yeu_cau(
        khoa["GenomeBuild"] == "GRCh38",
        "Sai GenomeBuild",
    )

    yeu_cau(
        khoa["So_ca_the"] == 3202,
        "Sai so ca the",
    )

    yeu_cau(
        khoa["So_nhom_gia_dinh"] == 1849,
        "Sai so nhom gia dinh",
    )

    yeu_cau(
        khoa["Train"] == {
            "So_ca_the": 2561,
            "So_nhom_gia_dinh": 1480,
        },
        "Sai thong tin Train trong khoa",
    )

    yeu_cau(
        khoa["Test"] == {
            "So_ca_the": 641,
            "So_nhom_gia_dinh": 369,
        },
        "Sai thong tin Test trong khoa",
    )

    yeu_cau(
        khoa["So_CV_fold"] == 5,
        "Sai so CV fold",
    )

    yeu_cau(
        khoa["Train_test_seed"] == 2
        and khoa["Train_test_fold"] == 2
        and khoa["CV_seed"] == 0,
        "Sai cau hinh split/CV",
    )

    yeu_cau(
        khoa["So_cap_king_khac_tap"] == 0,
        "Co cap KING khac tap",
    )

    yeu_cau(
        khoa["So_cap_king_khac_fold"] == 0,
        "Co cap KING khac fold",
    )

    quy_tac = khoa["Quy_tac"]

    for ten in [
        "Su_dung_test_de_loc_SNP",
        "Su_dung_test_de_chon_AIM",
        "Su_dung_test_de_toi_uu_ML",
    ]:
        yeu_cau(
            quy_tac[ten] is False,
            f"Vi pham quy tac: {ten}",
        )

    yeu_cau(
        quy_tac["Fit_tien_xu_ly_tren_fold_training"]
        is True,
        "Sai quy tac preprocessing",
    )

    cau_truc = khoa["QC_cau_truc"]
    qc = khoa["QC_genome"]

    yeu_cau(
        cau_truc["Trang_thai"] == "DA_CO_DINH",
        "QC cau truc chua khoa",
    )

    yeu_cau(
        cau_truc["Nhom_giu"] == ["A", "B1"],
        "Sai nhom SNP giu lai",
    )

    yeu_cau(
        cau_truc["Nhom_loai"] == ["C"],
        "Sai nhom SNP loai",
    )

    yeu_cau(
        cau_truc["Nhom_khong_phat_sinh"] == ["B2"],
        "Sai thong tin nhom B2",
    )

    yeu_cau(
        cau_truc["So_SNP_ban_dau"] == 61599150,
        "Sai so SNP ban dau",
    )

    yeu_cau(
        cau_truc["So_SNP_loai"] == 1249706,
        "Sai so SNP loai",
    )

    yeu_cau(
        cau_truc["So_SNP_giu"] == 60349444,
        "Sai so SNP giu",
    )

    yeu_cau(
        cau_truc["So_SNP_ban_dau"]
        - cau_truc["So_SNP_loai"]
        == cau_truc["So_SNP_giu"],
        "So SNP QC cau truc khong nhat quan",
    )

    yeu_cau(
        qc["Trang_thai"] == "DA_CO_DINH",
        "QC Genome chua khoa",
    )

    yeu_cau(
        qc["GenomeBuild"] == "GRCh38",
        "Sai GenomeBuild QC",
    )

    yeu_cau(
        qc["Pham_vi_NST"] == list(range(1, 23)),
        "QC khong du 22 NST",
    )

    yeu_cau(
        qc["Loai_bien_the"] == "Biallelic SNP ACGT",
        "Sai loai bien the",
    )

    yeu_cau(
        qc["So_SNP_ban_dau"] == 61599150
        and qc["So_SNP_sau_cau_truc"] == 60349444,
        "Sai so SNP QC Genome",
    )

    yeu_cau(
        qc["MAC_toi_thieu"] == 5,
        "Sai nguong MAC",
    )

    yeu_cau(
        qc["MAF_toi_thieu"] is None,
        "MAF khong dung thiet ke",
    )

    yeu_cau(
        qc["Loc_HWE_quan_the_gop"] is False,
        "Sai quy tac HWE",
    )

    yeu_cau(
        qc["QC_rieng_theo_fold"] is True,
        "QC khong rieng theo fold",
    )

    yeu_cau(
        qc["Dung_giao_5_fold_de_loc"] is False,
        "Khong duoc dung giao 5 fold de loc",
    )

    yeu_cau(
        qc["Su_dung_test_de_loc"] is False,
        "QC su dung Test",
    )

    yeu_cau(
        qc["Ap_dung_cho_panel_tham_chieu"] is False,
        "Sai quy tac panel tham chieu",
    )

    missing = qc["Missingness"]

    yeu_cau(
        missing["So_ca_the"] == 2561,
        "Sai so mau Missingness",
    )

    yeu_cau(
        missing["So_genotype"] == 2561 * 60349444,
        "Sai tong so genotype",
    )

    yeu_cau(
        missing["So_missing"] == 0
        and missing["So_SNP_loai"] == 0,
        "Sai ket qua Missingness",
    )

    mac_mong_doi = {
        "1": 27746115,
        "2": 27731910,
        "3": 27732538,
        "4": 27762268,
        "5": 27742306,
    }

    yeu_cau(
        qc["So_SNP_giu_theo_fold"] == mac_mong_doi,
        "Sai so SNP MAC5 theo fold",
    )

    yeu_cau(
        qc["So_danh_sach_SNP"] == 110,
        "Sai so danh sach SNP MAC5",
    )

    phan_bo = qc["So_SNP_theo_so_fold"]

    yeu_cau(
        set(phan_bo) == {
            str(i) for i in range(6)
        },
        "Sai phan bo so fold",
    )

    yeu_cau(
        sum(phan_bo.values()) == 60349444,
        "Sai tong phan bo SNP",
    )

    yeu_cau(
        sum(
            int(k) * v
            for k, v in phan_bo.items()
        ) == sum(mac_mong_doi.values()),
        "Phan bo MAC5 khong nhat quan",
    )

    # Doi chieu cac file duoc ghi trong khoa QC

    so_file_thiet_ke = kiem_tra_nhom_sha(
        khoa["SHA256_file_dau_vao"]
    )

    so_file_cv = kiem_tra_nhom_sha(
        khoa["SHA256_danh_sach_CV"],
        splits,
    )

    so_file_cau_truc = kiem_tra_nhom_sha(
        cau_truc["SHA256_file"]
    )

    so_file_nst = kiem_tra_nhom_sha(
        cau_truc["SHA256_bao_cao_NST"]
    )

    so_file_missing = kiem_tra_nhom_sha(
        qc["SHA256_missingness"]
    )

    so_file_qc = kiem_tra_nhom_sha(
        qc["SHA256_bao_cao"]
    )

    return {
        "GenomeBuild": qc["GenomeBuild"],
        "So_NST": len(qc["Pham_vi_NST"]),
        "So_SNP_ban_dau": qc["So_SNP_ban_dau"],
        "So_SNP_sau_cau_truc": (
            qc["So_SNP_sau_cau_truc"]
        ),
        "MAC_toi_thieu": qc["MAC_toi_thieu"],
        "MAF_toi_thieu": qc["MAF_toi_thieu"],
        "So_missing": missing["So_missing"],
        "So_SNP_MAC5_theo_fold": mac_mong_doi,
        "SHA256_thiet_ke": so_file_thiet_ke,
        "SHA256_danh_sach_CV": so_file_cv,
        "SHA256_QC_cau_truc": so_file_cau_truc,
        "SHA256_bao_cao_NST": so_file_nst,
        "SHA256_missingness": so_file_missing,
        "SHA256_bao_cao_QC": so_file_qc,
    }


def tim_sha_theo_duong_dan(obj, duong_dan):
    """
    Tim SHA256 theo khoa duong dan trong JSON.

    Khong chap nhan mot hash bat ky chi vi hash do
    xuat hien o vi tri khac trong checkpoint.
    """

    duong_dan = Path(duong_dan).resolve()

    duong_dan_tuong_doi = duong_dan.relative_to(
        goc
    ).as_posix()

    duong_dan_tuyet_doi = duong_dan.as_posix()

    cac_sha = set()

    def duyet(x):

        if isinstance(x, dict):

            for k, v in x.items():

                ten = str(k).replace("\\", "/")

                if ten in {
                    duong_dan_tuong_doi,
                    duong_dan_tuyet_doi,
                }:
                    if (
                        isinstance(v, str)
                        and re.fullmatch(
                            r"[0-9a-fA-F]{64}", v
                        )
                    ):
                        cac_sha.add(v.lower())

                duyet(v)

        elif isinstance(x, list):

            for v in x:
                duyet(v)

    duyet(obj)

    yeu_cau(
        len(cac_sha) <= 1,
        f"Nhieu SHA256 mau thuan: {duong_dan}",
    )

    if cac_sha:
        return next(iter(cac_sha))

    return None


def kiem_tra_bang_nguon(
    duong_dan,
    khoa,
    ten_khoa,
):
    sha = tim_sha_theo_duong_dan(
        khoa,
        duong_dan,
    )

    yeu_cau(
        sha is not None,
        f"Khong tim thay SHA256 theo duong dan "
        f"trong khoa {ten_khoa}: {duong_dan}",
    )

    return kiem_tra_sha256(
        duong_dan,
        sha,
    )


def kiem_tra_train_test_cv():
    cot_chuoi = {
        "SampleID": str,
        "Population": str,
        "Superpopulation": str,
        "FamilyGroupFinal": str,
    }

    chia = doc_csv(
        splits / "chia_train_test.csv",
        cot_chuoi,
    )

    cv = doc_csv(
        splits / "cv_folds.csv",
        cot_chuoi,
    )

    cot_bat_buoc = list(cot_chuoi)

    yeu_cau(
        not chia[
            cot_bat_buoc + ["Tap"]
        ].isna().any().any(),
        "Thieu thong tin Train/Test",
    )

    yeu_cau(
        not cv[
            cot_bat_buoc + ["CV_Fold"]
        ].isna().any().any(),
        "Thieu thong tin CV",
    )

    yeu_cau(
        len(chia) == 3202,
        "Sai tong so ca the",
    )

    yeu_cau(
        chia["SampleID"].is_unique,
        "Trung SampleID Train/Test",
    )

    yeu_cau(
        cv["SampleID"].is_unique,
        "Trung SampleID CV",
    )

    yeu_cau(
        set(chia["Tap"]) == {"Train", "Test"},
        "Sai nhan Train/Test",
    )

    train = chia[chia["Tap"] == "Train"].copy()
    test = chia[chia["Tap"] == "Test"].copy()

    mau_train = set(train["SampleID"])
    mau_test = set(test["SampleID"])

    nhom_train = set(train["FamilyGroupFinal"])
    nhom_test = set(test["FamilyGroupFinal"])

    yeu_cau(len(train) == 2561, "Sai so mau Train")
    yeu_cau(len(test) == 641, "Sai so mau Test")

    yeu_cau(
        len(nhom_train) == 1480,
        "Sai so nhom Train",
    )

    yeu_cau(
        len(nhom_test) == 369,
        "Sai so nhom Test",
    )

    yeu_cau(
        not mau_train & mau_test,
        "Ro ri SampleID Train/Test",
    )

    yeu_cau(
        not nhom_train & nhom_test,
        "Ro ri FamilyGroupFinal Train/Test",
    )

    yeu_cau(
        mau_train == doc_danh_sach_mau(
            splits / "train_samples.txt"
        ),
        "Danh sach Train khong khop",
    )

    yeu_cau(
        mau_test == doc_danh_sach_mau(
            splits / "test_samples.txt"
        ),
        "Danh sach Test khong khop",
    )

    yeu_cau(
        set(cv["SampleID"]) == mau_train,
        "CV khong khop tap Train",
    )

    doi_chieu = cv[cot_bat_buoc].merge(
        train[cot_bat_buoc],
        on="SampleID",
        suffixes=("_cv", "_train"),
        validate="one_to_one",
    )

    for cot in cot_bat_buoc[1:]:

        yeu_cau(
            doi_chieu[f"{cot}_cv"].equals(
                doi_chieu[f"{cot}_train"]
            ),
            f"Metadata CV khong khop: {cot}",
        )

    yeu_cau(
        set(cv["CV_Fold"]) == set(cac_fold),
        "CV khong du 5 fold",
    )

    so_fold_nhom = cv.groupby(
        "FamilyGroupFinal"
    )["CV_Fold"].nunique()

    yeu_cau(
        so_fold_nhom.max() == 1,
        "Nhom gia dinh xuat hien o nhieu fold",
    )

    # Doi chieu danh sach mau cua tung fold

    for fold in cac_fold:

        train_fold = set(
            cv.loc[
                cv["CV_Fold"] != fold,
                "SampleID",
            ]
        )

        val_fold = set(
            cv.loc[
                cv["CV_Fold"] == fold,
                "SampleID",
            ]
        )

        yeu_cau(
            train_fold == doc_danh_sach_mau(
                splits / "cv_samples"
                / f"fold_{fold}_train.txt"
            ),
            f"Danh sach Training fold {fold} sai",
        )

        yeu_cau(
            val_fold == doc_danh_sach_mau(
                splits / "cv_samples"
                / f"fold_{fold}_validation.txt"
            ),
            f"Danh sach Validation fold {fold} sai",
        )

    bao_cao = []

    for cap in cac_cap:

        if cap == "5":
            tap = cv
            cot_nhan = "Superpopulation"

        elif cap == "26":
            tap = cv
            cot_nhan = "Population"

        else:
            tap = cv[
                cv["Superpopulation"] == cap
            ]
            cot_nhan = "Population"

        cac_lop = set(tap[cot_nhan])

        yeu_cau(
            len(cac_lop) == so_lop_theo_cap[cap],
            f"Sai so lop cap {cap}",
        )

        for fold in cac_fold:

            tr = tap[tap["CV_Fold"] != fold]
            va = tap[tap["CV_Fold"] == fold]

            yeu_cau(
                set(tr[cot_nhan]) == cac_lop,
                f"Thieu lop Training: {cap}, {fold}",
            )

            yeu_cau(
                set(va[cot_nhan]) == cac_lop,
                f"Thieu lop Validation: {cap}, {fold}",
            )

            giao_mau = (
                set(tr["SampleID"])
                & set(va["SampleID"])
            )

            giao_nhom = (
                set(tr["FamilyGroupFinal"])
                & set(va["FamilyGroupFinal"])
            )

            yeu_cau(
                not giao_mau,
                f"Ro ri SampleID: {cap}, {fold}",
            )

            yeu_cau(
                not giao_nhom,
                f"Ro ri gia dinh: {cap}, {fold}",
            )

            bao_cao.append({
                "Cap": cap,
                "Fold": fold,
                "So_mau_train": len(tr),
                "So_mau_validation": len(va),
                "So_lop_train": tr[cot_nhan].nunique(),
                "So_lop_validation": va[cot_nhan].nunique(),
                "So_mau_giao": len(giao_mau),
                "So_nhom_giao": len(giao_nhom),
            })

    thong_ke = {
        "So_ca_the": len(chia),
        "So_ca_the_Train": len(train),
        "So_ca_the_Test": len(test),
        "So_nhom_Train": len(nhom_train),
        "So_nhom_Test": len(nhom_test),
        "So_mau_giao": len(mau_train & mau_test),
        "So_nhom_giao": len(nhom_train & nhom_test),
        "So_fold": len(cac_fold),
        "So_cap": len(cac_cap),
    }

    return (
        thong_ke,
        pd.DataFrame(bao_cao),
        mau_train,
    )


def kiem_tra_baseline(khoa_ml):
    duong_dan = (
        ml_root
        / "tong_hop"
        / "tat_ca_model"
        / "tong_hop_5_fold.csv"
    )

    sha = kiem_tra_bang_nguon(
        duong_dan,
        khoa_ml,
        "ML",
    )

    ml = doc_csv(
        duong_dan,
        {
            "Cap": str,
            "Panel": str,
            "Model": str,
        },
    )

    cot_khoa = ["Model", "Cap", "Panel"]

    to_hop_mong_doi = set(
        product(
            cac_model,
            cac_cap,
            cac_panel,
        )
    )

    to_hop_thuc_te = set(
        ml[cot_khoa].itertuples(
            index=False,
            name=None,
        )
    )

    yeu_cau(
        len(ml) == 168,
        "Baseline khong du 168 cau hinh",
    )

    yeu_cau(
        not ml.duplicated(cot_khoa).any(),
        "Trung cau hinh Baseline",
    )

    yeu_cau(
        to_hop_thuc_te == to_hop_mong_doi,
        "Sai khong gian cau hinh Baseline",
    )

    cot_metric = [
        "Macro_F1_mean",
        "Macro_F1_std",
        "Accuracy_mean",
        "Balanced_Accuracy_mean",
        "Macro_Precision_mean",
        "Macro_Recall_mean",
    ]

    cot_so = cot_metric + [
        "SNP_mean",
        "Thoi_gian_train_s_mean",
        "Thoi_gian_predict_s_mean",
    ]

    for cot in cot_so:

        yeu_cau(
            cot in ml.columns,
            f"Thieu cot Baseline: {cot}",
        )

        ml[cot] = pd.to_numeric(
            ml[cot],
            errors="raise",
        )

        yeu_cau(
            np.isfinite(ml[cot]).all(),
            f"Gia tri khong huu han: {cot}",
        )

    for cot in cot_metric:

        yeu_cau(
            ml[cot].between(0, 1).all(),
            f"Metric ngoai khoang [0,1]: {cot}",
        )

    yeu_cau(
        (ml["SNP_mean"] > 0).all(),
        "So SNP khong hop le",
    )

    for cot in [
        "Thoi_gian_train_s_mean",
        "Thoi_gian_predict_s_mean",
    ]:

        yeu_cau(
            (ml[cot] >= 0).all(),
            f"Thoi gian am: {cot}",
        )

    ml["total_time_mean_s"] = (
        ml["Thoi_gian_train_s_mean"]
        + ml["Thoi_gian_predict_s_mean"]
    )

    return ml, sha


def lay_dong_hang_tot_nhat(df, cot_nhom):
    diem_max = df.groupby(
        cot_nhom
    )["Macro_F1_mean"].transform("max")

    mask = np.isclose(
        df["Macro_F1_mean"],
        diem_max,
        atol=1e-12,
        rtol=0,
    )

    cot_sap_xep = list(
        dict.fromkeys(
            cot_nhom + ["Model", "Panel"]
        )
    )

    return df.loc[mask].sort_values(
        cot_sap_xep
    ).reset_index(drop=True)


def tong_hop_baseline(ml):
    bang_aim = ml[
        ml["Panel"].isin(panel_aim)
    ].copy()

    bang_ref = ml[
        ml["Panel"].isin(panel_tham_chieu)
    ].copy()

    aim_tot_nhat = lay_dong_hang_tot_nhat(
        bang_aim,
        ["Cap", "Model"],
    )

    tot_nhat_theo_cap = lay_dong_hang_tot_nhat(
        ml,
        ["Cap"],
    )

    tong_hop = ml.groupby(
        ["Model", "Panel"],
        as_index=False,
    ).agg(
        So_cap=("Cap", "nunique"),
        Macro_F1_overall=("Macro_F1_mean", "mean"),
        Macro_F1_cap_thap_nhat=(
            "Macro_F1_mean", "min"
        ),
        Macro_F1_std_mean=("Macro_F1_std", "mean"),
        Accuracy_overall=("Accuracy_mean", "mean"),
        Balanced_Accuracy_overall=(
            "Balanced_Accuracy_mean", "mean"
        ),
        SNP_mean_7_cap=("SNP_mean", "mean"),
        Thoi_gian_mean_7_cap_s=(
            "total_time_mean_s", "mean"
        ),
    )

    yeu_cau(
        len(tong_hop) == 24,
        "Sai so to hop Model x Panel",
    )

    yeu_cau(
        (tong_hop["So_cap"] == 7).all(),
        "Thieu cap trong tong hop Baseline",
    )

    tong_hop = tong_hop.sort_values(
        [
            "Macro_F1_overall",
            "SNP_mean_7_cap",
            "Thoi_gian_mean_7_cap_s",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    return (
        aim_tot_nhat,
        bang_ref,
        tot_nhat_theo_cap,
        tong_hop,
    )


def kiem_tra_khong_gian_ung_vien(
    khoa_aim,
    mau_train,
):
    thu_muc_ld = aim / "ld_genome" / "tong_hop"

    cac_bang = {
        "MAC": (
            thu_muc_ld / "mac_theo_fold.csv",
            35,
        ),
        "LD": (
            thu_muc_ld / "ld_theo_fold.csv",
            945,
        ),
        "Panel": (
            thu_muc_ld / "cau_hinh_panel_theo_fold.csv",
            1890,
        ),
        "Jaccard": (
            thu_muc_ld / "jaccard_giua_fold.csv",
            3780,
        ),
    }

    ket_qua = {}

    for ten, (duong_dan, so_dong) in cac_bang.items():

        sha = kiem_tra_bang_nguon(
            duong_dan,
            khoa_aim,
            "AIM",
        )

        df = doc_csv(duong_dan)

        yeu_cau(
            len(df) == so_dong,
            f"Sai so dong bang {ten}",
        )

        yeu_cau(
            not df.duplicated().any(),
            f"Trung dong bang {ten}",
        )

        ket_qua[ten] = {
            "So_dong": len(df),
            "Duong_dan": duong_dan.relative_to(
                goc
            ).as_posix(),
            "SHA256": sha,
            "Trang_thai_SHA256": "OK",
        }

    bao_cao = []

    for fold, cap in product(cac_fold, cac_cap):

        thu_muc_panel = (
            aim
            / "panel_ung_vien"
            / f"fold{fold}"
            / cap
        )

        thu_muc_genotype = (
            du_lieu
            / "genotypes"
            / "aim_benchmark_full"
            / f"fold{fold}"
            / cap
        )

        cac_file_panel = [
            thu_muc_panel / "danh_sach_ung_vien.csv",
            thu_muc_panel / "thu_hang_panel.npy",
            thu_muc_panel / "cau_hinh_panel.csv",
        ]

        cac_file_genotype = [
            thu_muc_genotype / "genotype_aim.npy",
            thu_muc_genotype / "danh_sach_snp.csv",
            thu_muc_genotype / "danh_sach_mau.csv",
            thu_muc_genotype / "checkpoint.json",
        ]

        for duong_dan in (
            cac_file_panel + cac_file_genotype
        ):

            yeu_cau(
                duong_dan.is_file(),
                f"Thieu file: {duong_dan}",
            )

        cau_hinh = doc_csv(cac_file_panel[2])

        yeu_cau(
            len(cau_hinh) == 54,
            f"Sai so cau hinh: {fold}, {cap}",
        )

        yeu_cau(
            not cau_hinh.duplicated().any(),
            f"Trung cau hinh: {fold}, {cap}",
        )

        X = np.load(
            cac_file_genotype[0],
            mmap_mode="r",
            allow_pickle=False,
        )

        snp = doc_csv(cac_file_genotype[1])

        mau = doc_csv(
            cac_file_genotype[2],
            {"SampleID": str},
        )

        yeu_cau(
            X.ndim == 2,
            f"Genotype khong phai ma tran: {fold}, {cap}",
        )

        yeu_cau(
            X.shape == (len(mau), len(snp)),
            f"Sai kich thuoc genotype: {fold}, {cap}",
        )

        yeu_cau(
            X.shape[0] == 2561,
            f"Sai so mau genotype: {fold}, {cap}",
        )

        yeu_cau(
            X.shape[1] > 0,
            f"Genotype khong co SNP: {fold}, {cap}",
        )

        yeu_cau(
            X.dtype == np.uint8,
            f"Sai dtype genotype: {fold}, {cap}",
        )

        yeu_cau(
            not snp["VariantID"].isna().any()
            and snp["VariantID"].is_unique,
            f"VariantID khong hop le: {fold}, {cap}",
        )

        yeu_cau(
            mau["SampleID"].is_unique,
            f"Trung SampleID: {fold}, {cap}",
        )

        yeu_cau(
            set(mau["SampleID"]) == mau_train,
            f"Mau genotype khong khop Train: {fold}, {cap}",
        )

        # Kiem tra dosage theo block de tiet kiem RAM

        for bat_dau in range(0, X.shape[1], 4096):

            ket_thuc = min(
                bat_dau + 4096,
                X.shape[1],
            )

            block = X[:, bat_dau:ket_thuc]

            yeu_cau(
                int(block.max()) <= 2,
                f"Genotype ngoai 0/1/2: {fold}, {cap}",
            )

        del block

        bao_cao.append({
            "Fold": fold,
            "Cap": cap,
            "So_cau_hinh_panel": len(cau_hinh),
            "So_mau_genotype_baseline": X.shape[0],
            "So_SNP_genotype_baseline": X.shape[1],
            "Dung_luong_genotype_byte": (
                cac_file_genotype[0].stat().st_size
            ),
            "Genotype_hop_le": True,
        })

        del X

    bao_cao = pd.DataFrame(bao_cao)

    yeu_cau(
        len(bao_cao) == 35,
        "Khong du 35 to hop Fold x Cap",
    )

    yeu_cau(
        bao_cao["So_cau_hinh_panel"].sum() == 1890,
        "Khong du 1890 cau hinh panel",
    )

    return ket_qua, bao_cao


def tao_protocol(
    thong_ke,
    khoa,
    qc,
    sha_ml,
    khong_gian,
):
    return {
        "Phan": 9,
        "Buoc": "9.1",
        "Ten": "Toi uu hoa panel AIM-SNP moi",

        "Trang_thai": "DA_THIET_KE_CHO_XAC_NHAN",

        "Muc_tieu": {
            "Chinh": (
                "Lua chon mot huong xay dung panel "
                "va model thong nhat cho 7 cap."
            ),
            "Cac_cap": cac_cap,
            "Trong_so_moi_cap": 1 / 7,
            "Cong_thuc": (
                "F_overall = "
                "mean_7_cap(mean_5_fold(Macro_F1))"
            ),
            "Cho_phep_k_khac_nhau_theo_cap": True,
            "Cho_phep_SNP_khac_nhau_theo_cap": True,
        },

        "Du_lieu": {
            **thong_ke,
            "Seed_Train_Test": 2,
            "Fold_Test_da_chon": 2,
            "Seed_CV": 0,
            "Phuong_phap": "StratifiedGroupKFold",
            "Nhan_phan_tang": "Population",
            "Nhom": "FamilyGroupFinal",
            "Test_su_dung": "Phan 12",
            "Danh_gia_local": (
                "Conditional classification theo "
                "Superpopulation thuc te"
            ),
        },

        "QC": qc,

        "Khong_gian_khao_sat": {
            "Model": cac_model,
            "AIM": panel_aim,
            "Top_pct": [0.1, 0.5, 1.0],
            "Chien_luoc": [
                "Union",
                "Top_rieng",
            ],
            "LD": [
                {"Window_kb": 100, "r2": 0.8},
                {"Window_kb": 500, "r2": 0.5},
                {"Window_kb": 500, "r2": 0.2},
            ],
            "MAC": 5,
            "MAF": None,
            "So_cau_hinh_panel_Phan7": 1890,
            "Gioi_han_boi_baseline": False,
            "Tai_su_dung_genotype_baseline": True,
            "Trich_xuat_genotype_bo_sung": (
                "Thuc hien khi can tu genome_train"
            ),
            "Feature_selection_de_xuat": [
                "AIM_GST",
                "AIM_In",
                "AIM_MI",
                "AIM_RankAvg",
                "AIM_NormMean",
                "ANOVA_F",
                "Chi2",
                "MAC",
                "Random",
                "DT_gini",
                "ANOVA_XGB_gain",
            ],
            "Doi_chung": ["MAC", "Random"],
            "Random_seeds_de_xuat": [
                42, 123, 2026
            ],
            "Kich_thuoc_panel": None,
            "Hyperparameter_grid": None,
            "Kiem_tra_tuong_tac": True,
            "So_luong_cau_hinh_thuc_nghiem": None,
        },

        "Metric": {
            "Chinh": "Macro_F1_overall",
            "Phu": [
                "Macro_F1_tung_cap",
                "Macro_F1_std",
                "Accuracy",
                "Balanced_Accuracy",
                "Macro_Precision",
                "Macro_Recall",
                "So_SNP",
                "Thoi_gian_train",
                "Thoi_gian_predict",
                "Jaccard",
            ],
        },

        "Pareto": {
            "Toi_da_hoa": [
                "Macro_F1",
                "Jaccard",
            ],
            "Toi_thieu_hoa": [
                "So_SNP",
                "Thoi_gian",
            ],
            "Nguong_k_bat_buoc": None,
            "Nguong_Jaccard_bat_buoc": None,
            "Nguong_thoi_gian_bat_buoc": None,
            "Do_nhay_suy_giam_F1_de_xuat": [
                0.005,
                0.01,
                0.02,
            ],
            "Quy_tac_chon_cuoi": (
                "Xac dinh truoc khi phan tich Pareto; "
                "kiem tra ca 7 cap."
            ),
        },

        "Kiem_soat_leakage": {
            "Su_dung_Test_Phan9": False,
            "CV": "Development CV",
            "CV_sau_toi_uu_doc_lap": False,
            "Fit_QC_theo_mau": "Training fold",
            "Fit_AIM": "Training fold",
            "Fit_LD": "Training fold",
            "Fit_Feature_Selection": "Training fold",
            "Fit_preprocessing": "Training fold",
            "Nested_CV": (
                "Chi goi la Nested CV toan pipeline "
                "neu tinh lai cac buoc phu thuoc mau "
                "trong Inner Training."
            ),
            "Pilot_Phan7": (
                "Cac lua chon thiet ke da tham khao "
                "ket qua pilot tren Train."
            ),
            "Core_panel": (
                "Chi danh gia do on dinh; "
                "khong dung giao 5 fold de danh gia "
                "lai tren chinh 5 fold."
            ),
        },

        "Ke_hoach": {
            "9.1": "Thiet ke va kiem chung baseline",
            "9.2": "Khao sat Feature Selection",
            "9.3": "Toi uu phuong phap AIM",
            "9.4": "Toi uu Top AIM va LD",
            "9.5": "Toi uu kich thuoc panel",
            "9.6": "Toi uu hyperparameter va tuong tac",
            "9.7": "Danh gia do on dinh",
            "9.8": "Phan tich Pareto",
            "9.9": "Lua chon huong toi uu thong nhat",
            "9.10": "Kiem chung va khoa ket qua",
        },

        "SHA256_file_khoa": khoa,
        "SHA256_baseline_ML": sha_ml,
        "Bang_khong_gian_ung_vien": khong_gian,
    }


def tao_manifest():
    manifest = []

    for duong_dan, sha in sorted(
        sha_da_kiem_tra.items(),
        key=lambda x: str(x[0]),
    ):

        manifest.append({
            "Duong_dan": duong_dan.relative_to(
                goc
            ).as_posix(),
            "Dung_luong_byte": (
                duong_dan.stat().st_size
            ),
            "SHA256": sha,
            "Trang_thai": "OK",
        })

    return pd.DataFrame(manifest)


def main():

    # Kiem tra cac file khoa chinh thuc

    khoa, noi_dung_khoa = kiem_tra_file_khoa()

    print("SHA256 file khoa: 3/3 OK")

    # Kiem tra thiet ke va QC

    qc = kiem_tra_qc(
        noi_dung_khoa["QC"]
    )

    print(
        "SHA256 thiet ke:",
        qc["SHA256_thiet_ke"],
        "OK",
    )

    print(
        "SHA256 danh sach CV:",
        qc["SHA256_danh_sach_CV"],
        "OK",
    )

    print(
        "SHA256 QC cau truc:",
        qc["SHA256_QC_cau_truc"],
        "OK",
    )

    print(
        "SHA256 bao cao NST:",
        qc["SHA256_bao_cao_NST"],
        "OK",
    )

    print(
        "SHA256 Missingness:",
        qc["SHA256_missingness"],
        "OK",
    )

    print(
        "SHA256 bao cao QC:",
        qc["SHA256_bao_cao_QC"],
        "OK",
    )

    print(
        "SNP truoc/sau QC:",
        f"{qc['So_SNP_ban_dau']:,}/"
        f"{qc['So_SNP_sau_cau_truc']:,}",
    )

    print("MAC toi thieu:", qc["MAC_toi_thieu"])

    # Kiem tra Train/Test va CV

    (
        thong_ke,
        bao_cao_cv,
        mau_train,
    ) = kiem_tra_train_test_cv()

    print(
        "Train/Test:",
        f"{thong_ke['So_ca_the_Train']}/"
        f"{thong_ke['So_ca_the_Test']}",
    )

    print(
        "Nhom gia dinh Train/Test:",
        f"{thong_ke['So_nhom_Train']}/"
        f"{thong_ke['So_nhom_Test']}",
    )

    print("Ro ri SampleID va FamilyGroupFinal: 0")

    print(f"CV: {len(bao_cao_cv)}/35 OK")

    # Kiem tra Baseline

    ml, sha_ml = kiem_tra_baseline(
        noi_dung_khoa["ML"]
    )

    print("SHA256 Baseline ML: OK")
    print(f"Baseline: {len(ml)}/168 OK")

    (
        aim_tot_nhat,
        bang_ref,
        tot_nhat_theo_cap,
        tong_hop,
    ) = tong_hop_baseline(ml)

    # Kiem tra khong gian ung vien

    (
        khong_gian,
        bao_cao_ung_vien,
    ) = kiem_tra_khong_gian_ung_vien(
        noi_dung_khoa["AIM"],
        mau_train,
    )

    print("SHA256 bang ung vien AIM: 4/4 OK")

    print(
        "Panel ung vien:",
        bao_cao_ung_vien[
            "So_cau_hinh_panel"
        ].sum(),
    )

    print(
        "Genotype baseline:",
        f"{len(bao_cao_ung_vien)}/35 OK",
    )

    # Xay dung protocol

    protocol = tao_protocol(
        thong_ke,
        khoa,
        qc,
        sha_ml,
        khong_gian,
    )

    thu_muc_ra.mkdir(
        parents=True,
        exist_ok=True,
    )

    thu_muc_bao_cao.mkdir(
        parents=True,
        exist_ok=True,
    )

    luu_csv(
        bao_cao_cv,
        "kiem_tra_cv_7_cap.csv",
    )

    luu_csv(
        bao_cao_ung_vien,
        "kiem_tra_khong_gian_ung_vien.csv",
    )

    luu_csv(
        ml,
        "baseline_all_168_configs.csv",
    )

    luu_csv(
        aim_tot_nhat,
        "baseline_best_aim_by_cap_model.csv",
    )

    luu_csv(
        bang_ref,
        "baseline_reference_panels.csv",
    )

    luu_csv(
        tot_nhat_theo_cap,
        "baseline_overall_best_by_cap.csv",
    )

    luu_csv(
        tong_hop,
        "baseline_overall_7_cap.csv",
    )

    manifest = tao_manifest()

    luu_csv(
        manifest,
        "manifest_dau_vao.csv",
    )

    luu_json(
        thu_muc_ra / "kiem_tra_qc.json",
        qc,
    )

    luu_json(
        thu_muc_ra / "protocol.json",
        protocol,
    )

    cot_hien_thi = [
        "Cap",
        "Model",
        "Panel",
        "SNP_mean",
        "Macro_F1_mean",
    ]

    cot_tong_hop = [
        "Model",
        "Panel",
        "Macro_F1_overall",
        "Macro_F1_cap_thap_nhat",
        "SNP_mean_7_cap",
    ]

    bang_tot_nhat = tot_nhat_theo_cap[
        cot_hien_thi
    ].round(6).to_string(index=False)

    bang_tong_hop = tong_hop[
        cot_tong_hop
    ].round(6).to_string(index=False)

    bao_cao = f"""# Phan 9 - Thiet ke toi uu

## 1. Du lieu

- Train: 2561 ca the, 1480 nhom.
- Test: 641 ca the, 369 nhom.
- CV: 5 fold, 7 cap.
- Khong su dung genotype Test.

## 2. Quality Control

- GenomeBuild: GRCh38.
- SNP ban dau: 61,599,150.
- SNP sau QC cau truc: 60,349,444.
- MAC toi thieu: 5.
- MAF: khong co nguong co dinh.
- Missingness: 0.
- QC rieng theo fold.

## 3. Baseline tot nhat theo cap

{bang_tot_nhat}

## 4. Baseline tong hop 7 cap

{bang_tong_hop}

## 5. Khong gian ung vien

- 1890 cau hinh panel tu Phan 7.
- 35 to hop Fold x Cap.
- 4 model: KNN, NB, DT, XGB.
- 3 diem AIM: GST, In, MI.
- Khong gioi han boi genotype baseline.

## 6. Thiet ke toi uu

- Toi uu mot huong thong nhat cho 7 cap.
- Chua co dinh kich thuoc panel.
- Su dung Pareto de can bang cac tieu chi.
- CV la danh gia phat trien.
- Test chi su dung tai Phan 12.

## 7. Kiem chung

- SHA256 file khoa: 3/3 OK.
- So file doi chieu SHA256: {len(manifest)}.
- Baseline: 168/168.
- CV: 35/35.
- Panel ung vien: 1890.
- Genotype baseline: 35/35.

Protocol thiet ke ban dau; xem protocol_thuc_hien.json de doi chieu dien bien thuc te.
"""

    (
        thu_muc_bao_cao
        / "01_thiet_ke_va_baseline.md"
    ).write_text(
        bao_cao,
        encoding="utf-8",
    )

    print(
        "So file doi chieu SHA256:",
        len(manifest),
    )

    print(
        "\nBaseline tot nhat theo cap:\n"
        + bang_tot_nhat
    )

    print(
        "\nBaseline tong hop 7 cap:\n"
        + bang_tong_hop
    )

    print(
        "\nSHA256 protocol:",
        tinh_sha256(
            thu_muc_ra / "protocol.json"
        ),
    )


if __name__ == "__main__":
    main()
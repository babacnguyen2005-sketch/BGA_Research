"""
9.2c.2 - Tinh diem va xep hang Feature Selection.

1. Khong gian SNP:

    U = hop(P_1, P_2, ..., P_54)

- P_j: panel cua cau hinh AIM va LD thu j.
- U: hop SNP sau LD cua 54 cau hinh.
- Moi Fold-Cap co khong gian SNP rieng.

2. AIM Rank Average:

    S_j = -(R_GST_j + R_In_j + R_MI_j) / 3

- R: thu hang giam dan cua diem AIM.
- Hang bat dau tu 1.
- Diem bang nhau su dung thu hang trung binh.

3. AIM Normalized Mean:

    Z_mj = (S_mj - min(S_m)) / (max(S_m) - min(S_m))

    S_j = (Z_GST_j + Z_In_j + Z_MI_j) / 3

- m: phuong phap AIM.
- j: SNP.
- Neu max = min thi Z = 0.

4. ANOVA F:

    SSB_j = sum(n_c * (mean_cj - mean_j)^2)

    SSW_j = sum(sum((X_ij - mean_cj)^2))

    F_j = (SSB_j / (C - 1)) / (SSW_j / (N - C))

- N: so ca the Training.
- C: so lop.
- n_c: so ca the cua lop c.
- X_ij: ALT dosage cua ca the i tai SNP j.

5. Chi-square:

    O_cgj = count(Y_i = c, X_ij = g)

    E_cgj = n_c * n_gj / N

    Chi2_j = sum((O_cgj - E_cgj)^2 / E_cgj)

- c: lop quan the.
- g: genotype 0, 1, 2.
- O: tan so quan sat.
- E: tan so ky vong.
- Bo qua o co E = 0.
- Chi-square dung de xep hang, khong kiem dinh p-value.

6. Minor Allele Count:

    AC_j = sum(X_ij)

    MAC_j = min(AC_j, 2*N - AC_j)

7. Random Selection:

    S_j ~ Uniform(0, 1)

- Random seed: 42, 123, 2026.

8. Decision Tree Gini:

    G(t) = 1 - sum(p_c^2)

    Delta_G(t) = G(t)
                 - N_L/N_t * G(L)
                 - N_R/N_t * G(R)

    I_j = sum(N_t/N * Delta_G(t))

- t: node.
- p_c: ty le lop c tai node.
- N_t: so mau tai node.
- N_L, N_R: so mau tai node con.
- I_j: feature importance cua SNP j.

9. ANOVA + XGB Gain:

    A = Top_min(10000, |U|)(ANOVA_F)

    Gain_j = mean(gain cua cac split su dung SNP j)

- Chi huan luyen XGB tren tap A.
- SNP ngoai A khong duoc xep hang trong Hybrid.
- SNP trong A khong duoc dung co Gain = 0.

10. Phuong phap:

- Su dung phase9_core.py da kiem chung.
- Kiem tra SHA256 diem AIM tu Phan 7.
- Anh xa diem AIM bang Dong_ung_vien va VariantID.
- Tinh ANOVA va Chi-square theo block SNP.
- Kiem tra MAC tren Training.
- Huan luyen DT va XGB de tinh feature importance.
- Xep hang giam dan, dong diem theo VariantID.
- Luu diem float64 va thu hang uint32.
- Hang 0: SNP khong du dieu kien cua phuong phap.
- Tao checkpoint rieng cho tung Fold-Cap.
- Ho tro tiep tuc khi qua trinh bi gian doan.

11. Gia dinh:

- Genotype uint8, ALT dosage 0/1/2.
- Khong missing, imputation hoac scaling.
- Feature Selection chi su dung Training.
- Khong su dung genotype Validation de tinh diem.
- Khong su dung held-out Test.
- Khong tinh lai LD.
- Khong co dinh kich thuoc panel cuoi cung.
- Chi xep hang trong khong gian union sau LD.
- CV la danh gia phat trien, khong phai nested CV.
"""

from pathlib import Path
from itertools import product

import time

import numpy as np
import pandas as pd

from scipy.stats import rankdata
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import phase9_core as core


ROOT = core.ROOT

THU_MUC_RA = (
    core.FS_ROOT / "diem_feature_selection"
)

BLOCK_SIZE = 1024

SO_SNP_ANOVA_XGB = 10000

THREADS = 4

FILE_SCRIPT = Path(__file__).resolve()

FILE_CORE = Path(core.__file__).resolve()

CAC_PHUONG_PHAP = [
    "AIM_GST",
    "AIM_In",
    "AIM_MI",
    "AIM_RankAvg",
    "AIM_NormMean",
    "ANOVA_F",
    "Chi2",
    "MAC",
    "Random_42",
    "Random_123",
    "Random_2026",
    "DT_gini",
    "ANOVA_XGB_gain"
]


def yeu_cau(dieu_kien, thong_bao):

    core.yeu_cau(
        dieu_kien,
        thong_bao
    )


def bam_file(cac_file):

    return {
        core.ten_file(file):
            core.sha256_file(file)
        for file in cac_file
    }


def luu_csv(df, file):

    df.to_csv(
        file,
        index=False,
        encoding="utf-8-sig"
    )


def doc_diem_aim(du_lieu):

    fold = du_lieu["Fold"]
    cap = du_lieu["Cap"]

    khoa_aim = core.doc_khoa()["aim"]

    thu_muc = (
        core.PANEL_ROOT
        / f"fold{fold}"
        / cap
    )

    file_cp = thu_muc / "checkpoint.json"

    core.kiem_tra_file(
        file_cp,
        khoa_aim["SHA256_nguon"]
    )

    cp = core.doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Sai checkpoint panel ung vien"
    )

    cac_cot = [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC",
        f"GST_{cap}",
        f"In_{cap}",
        f"MI_{cap}"
    ]

    cac_file = []

    # Tim bang SNP theo cau truc cot

    for ten, sha in cp[
        "SHA256_dau_ra"
    ].items():

        file = ROOT / ten

        if file.suffix.lower() != ".csv":

            continue

        core.kiem_tra_sha(file, sha)

        core.kiem_tra_file(
            file,
            khoa_aim["SHA256_nguon"]
        )

        cot = pd.read_csv(
            file,
            nrows=0
        ).columns

        if set(cac_cot).issubset(cot):

            cac_file.append(file)

    yeu_cau(
        len(cac_file) == 1,
        "Khong xac dinh duoc bang diem AIM"
    )

    file_snp = cac_file[0]

    snp = pd.read_csv(
        file_snp,
        usecols=cac_cot
    )

    yeu_cau(
        len(snp) == cp["So_SNP_ung_vien"],
        "Sai so SNP ung vien"
    )

    yeu_cau(
        snp["VariantID"].is_unique,
        "Trung VariantID ung vien"
    )

    meta = du_lieu["metadata"]

    dong = meta[
        "Dong_ung_vien"
    ].to_numpy(dtype=np.int64)

    yeu_cau(
        (
            (dong >= 0)
            & (dong < len(snp))
        ).all(),
        "Dong ung vien ngoai pham vi"
    )

    snp = snp.iloc[
        dong
    ].reset_index(drop=True)

    for cot in [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC"
    ]:

        yeu_cau(
            np.array_equal(
                snp[cot].to_numpy(),
                meta[cot].to_numpy()
            ),
            f"Diem AIM khong khop: {cot}"
        )

    diem = {}

    for pp in ["GST", "In", "MI"]:

        x = snp[
            f"{pp}_{cap}"
        ].to_numpy(dtype=np.float64)

        yeu_cau(
            np.isfinite(x).all(),
            f"Diem AIM khong hop le: {pp}"
        )

        diem[f"AIM_{pp}"] = x

    return diem, [
        file_cp,
        file_snp
    ]


def chuan_hoa_minmax(x):

    a = float(x.min())

    b = float(x.max())

    if a == b:

        return np.zeros_like(
            x,
            dtype=np.float64
        )

    return (x - a) / (b - a)


def tinh_aim_ket_hop(diem):

    cac_diem = [
        diem["AIM_GST"],
        diem["AIM_In"],
        diem["AIM_MI"]
    ]

    cac_hang = [
        rankdata(
            -x,
            method="average"
        )
        for x in cac_diem
    ]

    diem["AIM_RankAvg"] = (
        -np.mean(
            cac_hang,
            axis=0
        )
    )

    diem["AIM_NormMean"] = (
        np.mean(
            [
                chuan_hoa_minmax(x)
                for x in cac_diem
            ],
            axis=0
        )
    )


def tinh_filter(du_lieu):

    y = du_lieu["y_train"]

    N = len(y)

    C = len(
        du_lieu["Danh_sach_lop"]
    )

    P = du_lieu["So_SNP"]

    yeu_cau(
        N > C > 1,
        "Khong du mau hoac lop"
    )

    n_lop = np.bincount(
        y,
        minlength=C
    ).astype(np.float64)

    yeu_cau(
        (n_lop > 0).all(),
        "Co lop Training rong"
    )

    dong_lop = [
        np.flatnonzero(y == c)
        for c in range(C)
    ]

    anova = np.zeros(
        P, dtype=np.float64
    )

    chi2 = np.zeros(
        P, dtype=np.float64
    )

    mac = np.zeros(
        P, dtype=np.float64
    )

    for a in range(
        0, P, BLOCK_SIZE
    ):

        b = min(
            a + BLOCK_SIZE, P
        )

        cot = np.arange(a, b)

        X = core.load_training_matrix(
            du_lieu,
            cot
        )

        # Dem genotype theo tung lop

        O = np.zeros(
            (C, 3, b - a),
            dtype=np.float64
        )

        for c, dong in enumerate(
            dong_lop
        ):

            gt = X[dong, :]

            for g in range(3):

                O[c, g, :] = (
                    (gt == g).sum(
                        axis=0
                    )
                )

        yeu_cau(
            (
                O.sum(axis=1)
                == n_lop[:, None]
            ).all(),
            "Sai tan so genotype"
        )

        # ANOVA F tu genotype counts

        tong_lop = (
            O[:, 1, :]
            + 2 * O[:, 2, :]
        )

        tong_binh_phuong_lop = (
            O[:, 1, :]
            + 4 * O[:, 2, :]
        )

        tong = tong_lop.sum(
            axis=0
        )

        mean = tong / N

        mean_lop = (
            tong_lop
            / n_lop[:, None]
        )

        SSB = (
            n_lop[:, None]
            * (mean_lop - mean)**2
        ).sum(axis=0)

        SSW = (
            tong_binh_phuong_lop
            - tong_lop**2
            / n_lop[:, None]
        ).sum(axis=0)

        # Loai sai so lam tron gan 0

        SSW = np.maximum(
            SSW, 0
        )

        MSB = SSB / (C - 1)

        MSW = SSW / (N - C)

        F = np.divide(
            MSB,
            MSW,
            out=np.zeros_like(MSB),
            where=MSW > 1e-12
        )

        # Phan tach hoan toan giua cac lop

        F[
            (MSW <= 1e-12)
            & (MSB > 1e-12)
        ] = np.inf

        anova[a:b] = F

        # Chi-square contingency table

        n_genotype = O.sum(
            axis=0
        )

        E = (
            n_lop[:, None, None]
            * n_genotype[None, :, :]
            / N
        )

        chi = np.divide(
            (O - E)**2,
            E,
            out=np.zeros_like(O),
            where=E > 0
        )

        chi2[a:b] = chi.sum(
            axis=(0, 1)
        )

        # Minor Allele Count

        mac[a:b] = np.minimum(
            tong,
            2 * N - tong
        )

    mac_cu = du_lieu[
        "metadata"
    ]["MAC"].to_numpy()

    yeu_cau(
        np.array_equal(
            mac,
            mac_cu
        ),
        "MAC Feature Selection khong khop"
    )

    yeu_cau(
        (mac >= 5).all(),
        "Phat hien SNP MAC < 5"
    )

    return {
        "ANOVA_F": anova,
        "Chi2": chi2,
        "MAC": mac
    }


def tinh_random(so_snp):

    diem = {}

    for seed in core.RANDOM_SEEDS:

        rng = np.random.default_rng(
            seed
        )

        diem[f"Random_{seed}"] = (
            rng.random(so_snp)
        )

    return diem


def tinh_dt_gini(du_lieu):

    cot = np.arange(
        du_lieu["So_SNP"]
    )

    X = core.load_training_matrix(
        du_lieu,
        cot
    )

    y = du_lieu["y_train"]

    model = DecisionTreeClassifier(
        criterion="gini",
        splitter="best",
        max_depth=15,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        class_weight=None,
        random_state=42,
        ccp_alpha=0.0
    )

    with threadpool_limits(
        limits=THREADS
    ):

        model.fit(X, y)

    diem = model.feature_importances_.astype(
        np.float64
    )

    yeu_cau(
        len(diem) == len(cot)
        and np.isfinite(diem).all()
        and (diem >= 0).all(),
        "Diem DT Gini khong hop le"
    )

    del X, model

    return diem


def tinh_anova_xgb(
    du_lieu,
    diem_anova
):

    P = du_lieu["So_SNP"]

    variant_id = du_lieu[
        "metadata"
    ]["VariantID"].to_numpy()

    thu_tu = core.xep_hang(
        diem_anova,
        variant_id
    )

    K = min(
        SO_SNP_ANOVA_XGB,
        P
    )

    cot = thu_tu[:K]

    X = core.load_training_matrix(
        du_lieu,
        cot
    )

    y = du_lieu["y_train"]

    C = len(
        du_lieu["Danh_sach_lop"]
    )

    model = XGBClassifier(
        booster="gbtree",
        objective="multi:softprob",
        num_class=C,
        eval_metric="mlogloss",
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        tree_method="hist",
        max_bin=4,
        subsample=1.0,
        colsample_bytree=1.0,
        min_child_weight=1,
        gamma=0,
        reg_lambda=1,
        reg_alpha=0,
        random_state=42,
        n_jobs=THREADS,
        verbosity=0
    )

    with threadpool_limits(
        limits=THREADS
    ):

        model.fit(X, y)

    gain = model.get_booster().get_score(
        importance_type="gain"
    )

    # -inf: SNP ngoai tap ANOVA

    diem = np.full(
        P,
        -np.inf,
        dtype=np.float64
    )

    diem[cot] = 0.0

    for ten, gia_tri in gain.items():

        yeu_cau(
            ten.startswith("f")
            and ten[1:].isdigit(),
            f"Sai ten feature XGB: {ten}"
        )

        j = int(ten[1:])

        yeu_cau(
            0 <= j < K,
            "Feature XGB ngoai pham vi"
        )

        yeu_cau(
            np.isfinite(gia_tri)
            and gia_tri >= 0,
            "Gain XGB khong hop le"
        )

        diem[cot[j]] = float(
            gia_tri
        )

    yeu_cau(
        int(np.isfinite(diem).sum()) == K,
        "Sai so SNP ANOVA-XGB"
    )

    del X, model

    return diem


def tao_thu_hang(
    diem,
    variant_id,
    mask
):

    P = len(diem)

    idx = np.flatnonzero(
        mask
    )

    thu_tu = core.xep_hang(
        diem[idx],
        variant_id[idx]
    )

    idx = idx[thu_tu]

    hang = np.zeros(
        P,
        dtype=np.uint32
    )

    hang[idx] = np.arange(
        1,
        len(idx) + 1,
        dtype=np.uint32
    )

    yeu_cau(
        np.array_equal(
            np.sort(hang[mask]),
            np.arange(
                1,
                len(idx) + 1
            )
        ),
        "Thu hang khong lien tuc"
    )

    yeu_cau(
        (hang[~mask] == 0).all(),
        "SNP ngoai mask co thu hang"
    )

    return hang


def kiem_tra_checkpoint(
    file_cp,
    fold,
    cap
):

    cp = core.doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Checkpoint Feature Selection khong hop le"
    )

    yeu_cau(
        cp["So_luot_xep_hang"] == 13
        and cp["So_phuong_phap"] == 11,
        "Sai so phuong phap checkpoint"
    )

    yeu_cau(
        cp["Su_dung_validation_tinh_diem"]
        is False
        and cp["Su_dung_test"] is False,
        "Checkpoint co ro ri du lieu"
    )

    for file in [
        FILE_SCRIPT,
        FILE_CORE
    ]:

        core.kiem_tra_file(
            file,
            cp["SHA256_script"]
        )

    for ten, sha in cp[
        "SHA256_nguon"
    ].items():

        core.kiem_tra_sha(
            ROOT / ten,
            sha
        )

    for ten, sha in cp[
        "SHA256_dau_ra"
    ].items():

        core.kiem_tra_sha(
            ROOT / ten,
            sha
        )

    return cp


def xu_ly_fold_cap(fold, cap):

    bat_dau = time.perf_counter()

    thu_muc = core.ensure_dir(
        THU_MUC_RA
        / f"fold{fold}"
        / cap
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    if file_cp.exists():

        cp = kiem_tra_checkpoint(
            file_cp,
            fold,
            cap
        )

        print(
            f"Fold {fold} - {cap}: "
            "checkpoint OK",
            flush=True
        )

        return cp

    du_lieu = core.load_dataset(
        fold,
        cap
    )

    P = du_lieu["So_SNP"]

    N = len(
        du_lieu["dong_train"]
    )

    meta = du_lieu[
        "metadata"
    ].copy()

    variant_id = meta[
        "VariantID"
    ].to_numpy(dtype=str)

    diem, file_aim = doc_diem_aim(
        du_lieu
    )

    tinh_aim_ket_hop(diem)

    diem.update(
        tinh_filter(du_lieu)
    )

    diem.update(
        tinh_random(P)
    )

    diem["DT_gini"] = tinh_dt_gini(
        du_lieu
    )

    diem["ANOVA_XGB_gain"] = (
        tinh_anova_xgb(
            du_lieu,
            diem["ANOVA_F"]
        )
    )

    yeu_cau(
        set(diem)
        == set(CAC_PHUONG_PHAP),
        "Thieu phuong phap Feature Selection"
    )

    ma_tran_diem = np.empty(
        (13, P),
        dtype=np.float64
    )

    ma_tran_hang = np.empty(
        (13, P),
        dtype=np.uint32
    )

    thong_ke = []

    for dong, pp in enumerate(
        CAC_PHUONG_PHAP
    ):

        x = diem[pp]

        yeu_cau(
            x.shape == (P,)
            and not np.isnan(x).any(),
            f"Sai diem: {pp}"
        )

        if pp == "ANOVA_XGB_gain":

            mask = np.isfinite(x)

        else:

            mask = np.ones(
                P,
                dtype=bool
            )

        hang = tao_thu_hang(
            x,
            variant_id,
            mask
        )

        ma_tran_diem[dong] = x

        ma_tran_hang[dong] = hang

        thong_ke.append({
            "Fold": fold,
            "Cap": cap,
            "Dong_mang": dong,
            "Phuong_phap": pp,
            "So_ca_the_training": N,
            "So_lop": len(
                du_lieu["Danh_sach_lop"]
            ),
            "So_SNP_union": P,
            "So_SNP_xep_hang": int(
                mask.sum()
            ),
            "So_SNP_khong_xep_hang": int(
                (~mask).sum()
            ),
            "So_diem_duong": int(
                ((x > 0) & mask).sum()
            ),
            "So_diem_0": int(
                ((x == 0) & mask).sum()
            ),
            "So_diem_am": int(
                ((x < 0) & mask).sum()
            ),
            "So_diem_duong_vo_cuc": int(
                np.isposinf(x).sum()
            ),
            "So_diem_am_vo_cuc": int(
                np.isneginf(x).sum()
            ),
            "Diem_max": float(
                x[mask].max()
            ),
            "Diem_min": float(
                x[mask].min()
            )
        })

    file_diem = (
        thu_muc / "diem_fs.npy"
    )

    file_hang = (
        thu_muc / "thu_hang_fs.npy"
    )

    file_snp = (
        thu_muc / "danh_sach_snp.csv"
    )

    file_pp = (
        thu_muc / "phuong_phap_fs.csv"
    )

    np.save(
        file_diem,
        ma_tran_diem,
        allow_pickle=False
    )

    np.save(
        file_hang,
        ma_tran_hang,
        allow_pickle=False
    )

    meta.insert(
        0,
        "Cot_FS",
        np.arange(P)
    )

    luu_csv(
        meta,
        file_snp
    )

    df = pd.DataFrame(
        thong_ke
    )

    luu_csv(
        df,
        file_pp
    )

    # Kiem tra mang sau khi luu

    diem_luu = np.load(
        file_diem,
        mmap_mode="r",
        allow_pickle=False
    )

    hang_luu = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        diem_luu.dtype == np.float64
        and diem_luu.shape == (13, P),
        "Sai mang diem da luu"
    )

    yeu_cau(
        hang_luu.dtype == np.uint32
        and hang_luu.shape == (13, P),
        "Sai mang thu hang da luu"
    )

    yeu_cau(
        np.array_equal(
            diem_luu,
            ma_tran_diem
        ),
        "Diem da luu khong khop"
    )

    yeu_cau(
        np.array_equal(
            hang_luu,
            ma_tran_hang
        ),
        "Thu hang da luu khong khop"
    )

    del diem_luu, hang_luu

    meta_luu = pd.read_csv(
        file_snp
    )

    yeu_cau(
        np.array_equal(
            meta_luu["Cot_FS"],
            np.arange(P)
        )
        and meta_luu["VariantID"].tolist()
        == meta["VariantID"].tolist(),
        "Sai metadata FS da luu"
    )

    # Chuoi SHA256 nguon

    file_nguon = [
        core.AIM_ROOT
        / "khoa_aim_selection.json",

        core.ML_ROOT
        / "khoa_ml_benchmark.json",

        core.PHASE9
        / "00_thiet_ke/protocol.json",

        core.BAO_PHU
        / "checkpoint.json",

        core.BO_SUNG
        / "tong_hop/checkpoint.json",

        core.GENO_ROOT
        / "tong_hop/checkpoint.json",

        core.BAO_PHU
        / f"fold{fold}"
        / cap
        / "anh_xa_genotype.csv",

        core.GENO_ROOT
        / f"fold{fold}"
        / cap
        / "checkpoint.json",

        core.BO_SUNG
        / f"fold{fold}"
        / cap
        / "checkpoint.json",

        core.GENO_ROOT
        / f"fold{fold}"
        / cap
        / "genotype_aim.npy",

        core.BO_SUNG
        / f"fold{fold}"
        / cap
        / "genotype_bo_sung.npy",

        core.SPLITS
        / "train_samples.txt",

        core.SPLITS
        / "cv_folds.csv",

        *file_aim
    ]

    sha_nguon = {}

    for file in file_nguon:

        ten = core.ten_file(file)

        yeu_cau(
            ten in core.SHA_DA_KIEM_TRA,
            f"Nguon chua kiem tra: {ten}"
        )

        sha_nguon[ten] = (
            core.SHA_DA_KIEM_TRA[ten]
        )

    thoi_gian = (
        time.perf_counter()
        - bat_dau
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2c.2",
        "Fold": fold,
        "Cap": cap,
        "So_ca_the_training": N,
        "So_lop": len(
            du_lieu["Danh_sach_lop"]
        ),
        "Danh_sach_lop": (
            du_lieu["Danh_sach_lop"]
        ),
        "So_SNP_union": P,
        "So_MAC_khop": P,
        "So_phuong_phap": 11,
        "So_luot_xep_hang": 13,
        "Danh_sach_phuong_phap": (
            CAC_PHUONG_PHAP
        ),
        "Random_seeds": (
            core.RANDOM_SEEDS
        ),
        "DT_max_depth": 15,
        "XGB_n_estimators": 50,
        "XGB_max_depth": 4,
        "XGB_learning_rate": 0.1,
        "ANOVA_XGB_so_SNP": min(
            SO_SNP_ANOVA_XGB,
            P
        ),
        "Chi2": (
            "Genotype contingency table"
        ),
        "AIM_RankAvg_ties": "average",
        "Xep_hang_dong_diem": "VariantID",
        "Hang_0_la_SNP_khong_xep_hang": True,
        "Kieu_du_lieu_diem": "float64",
        "Kieu_du_lieu_thu_hang": "uint32",
        "Su_dung_validation_tinh_diem": False,
        "Su_dung_test": False,
        "Da_danh_gia_ML": False,
        "Co_dinh_kich_thuoc_panel": False,
        "Tinh_lai_LD": False,
        "Thoi_gian_s": thoi_gian,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file([
            file_diem,
            file_hang,
            file_snp,
            file_pp
        ])
    }

    core.save_json(
        file_cp,
        cp
    )

    print(
        f"Fold {fold} - {cap}: "
        f"{P:,} SNP, "
        f"13/13 FS, "
        f"MAC {P:,}/{P:,}, "
        f"{thoi_gian / 60:.2f} phut",
        flush=True
    )

    return cp


def tong_hop_ket_qua():

    cac_bang = []

    cac_checkpoint = []

    sha_checkpoint = {}

    for fold, cap in product(
        core.FOLDS,
        core.CAPS
    ):

        thu_muc = (
            THU_MUC_RA
            / f"fold{fold}"
            / cap
        )

        file_cp = (
            thu_muc / "checkpoint.json"
        )

        if not file_cp.exists():

            continue

        cp = kiem_tra_checkpoint(
            file_cp,
            fold,
            cap
        )

        file_pp = (
            thu_muc
            / "phuong_phap_fs.csv"
        )

        df = pd.read_csv(
            file_pp,
            dtype={"Cap": str}
        )

        yeu_cau(
            len(df) == 13
            and df["Phuong_phap"].tolist()
            == CAC_PHUONG_PHAP,
            "Sai bang tong hop FS"
        )

        yeu_cau(
            (df["Fold"] == fold).all()
            and (df["Cap"] == cap).all(),
            "Sai Fold-Cap bang FS"
        )

        yeu_cau(
            (
                df["So_SNP_union"]
                == cp["So_SNP_union"]
            ).all(),
            "Sai so SNP bang FS"
        )

        cac_bang.append(df)

        cac_checkpoint.append(cp)

        sha_checkpoint[
            core.ten_file(file_cp)
        ] = core.sha256_file(
            file_cp
        )

    so_to_hop = len(
        cac_checkpoint
    )

    print(
        f"\nFeature Selection: "
        f"{so_to_hop}/35 Fold-Cap"
    )

    if so_to_hop != 35:

        return

    df = pd.concat(
        cac_bang,
        ignore_index=True
    )

    yeu_cau(
        len(df) == 455,
        "Sai tong luot xep hang"
    )

    yeu_cau(
        not df.duplicated([
            "Fold",
            "Cap",
            "Phuong_phap"
        ]).any(),
        "Trung cau hinh FS"
    )

    tong_snp = sum(
        cp["So_SNP_union"]
        for cp in cac_checkpoint
    )

    tong_mac = sum(
        cp["So_MAC_khop"]
        for cp in cac_checkpoint
    )

    yeu_cau(
        tong_snp == tong_mac == 4060159,
        "Sai tong SNP hoac MAC"
    )

    th = df.groupby(
        "Phuong_phap",
        as_index=False
    ).agg(
        So_to_hop=("Fold", "size"),
        So_SNP_union=(
            "So_SNP_union", "sum"
        ),
        So_SNP_xep_hang=(
            "So_SNP_xep_hang", "sum"
        ),
        So_SNP_khong_xep_hang=(
            "So_SNP_khong_xep_hang", "sum"
        ),
        So_diem_duong=(
            "So_diem_duong", "sum"
        ),
        So_diem_0=(
            "So_diem_0", "sum"
        ),
        So_diem_am=(
            "So_diem_am", "sum"
        )
    )

    yeu_cau(
        len(th) == 13
        and (th["So_to_hop"] == 35).all(),
        "Sai tong hop phuong phap"
    )

    thu_muc = core.ensure_dir(
        THU_MUC_RA / "tong_hop"
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    if file_cp.exists():

        cp = core.doc_json(
            file_cp
        )

        yeu_cau(
            cp["SHA256_checkpoint"]
            == sha_checkpoint,
            "Checkpoint Fold-Cap da thay doi"
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_dau_ra"]
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_script"]
        )

        print(
            "Checkpoint tong hop: OK"
        )

        return

    file_fold = (
        thu_muc
        / "diem_fs_theo_fold_cap.csv"
    )

    file_pp = (
        thu_muc
        / "tong_hop_phuong_phap_fs.csv"
    )

    luu_csv(
        df,
        file_fold
    )

    luu_csv(
        th,
        file_pp
    )

    tong_hang = int(
        df["So_SNP_xep_hang"].sum()
    )

    tong_thoi_gian = sum(
        cp["Thoi_gian_s"]
        for cp in cac_checkpoint
    )

    core.save_json(
        file_cp,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "Buoc": "9.2c.2",
            "So_fold": 5,
            "So_cap": 7,
            "So_to_hop_fold_cap": 35,
            "So_phuong_phap": 11,
            "So_luot_xep_hang": 455,
            "Tong_luot_SNP_union": tong_snp,
            "Tong_luot_MAC_khop": tong_mac,
            "Tong_luot_SNP_xep_hang": (
                tong_hang
            ),
            "Su_dung_validation_tinh_diem": False,
            "Su_dung_test": False,
            "Da_danh_gia_ML": False,
            "Co_dinh_kich_thuoc_panel": False,
            "Tong_thoi_gian_s": (
                tong_thoi_gian
            ),
            "SHA256_checkpoint": (
                sha_checkpoint
            ),
            "SHA256_script": bam_file([
                FILE_SCRIPT,
                FILE_CORE
            ]),
            "SHA256_dau_ra": bam_file([
                file_fold,
                file_pp
            ])
        }
    )

    print(
        th[[
            "Phuong_phap",
            "So_SNP_xep_hang",
            "So_SNP_khong_xep_hang"
        ]].to_string(index=False)
    )

    print(
        "\nLuot xep hang: 455/455"
    )

    print(
        f"Tong SNP union: {tong_snp:,}"
    )

    print(
        f"Tong MAC khop: {tong_mac:,}"
    )

    print(
        f"Tong SNP xep hang: {tong_hang:,}"
    )

    print(
        "Tong thoi gian:",
        f"{tong_thoi_gian / 3600:.4f} gio"
    )

    print(
        "SHA256 checkpoint:",
        core.sha256_file(file_cp)
    )


def main():

    ke_hoach = core.doc_tham_so()

    core.doc_khoa()

    for fold, cap in ke_hoach:

        xu_ly_fold_cap(
            fold,
            cap
        )

    tong_hop_ket_qua()


if __name__ == "__main__":
    main()
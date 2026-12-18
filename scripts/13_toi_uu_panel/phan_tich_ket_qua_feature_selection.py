"""
9.2e - Phan tich ket qua Feature Selection.

1. Tong hop Random:

    F_random(f,c,m,k) = sum(F_seed) / 3

- Random seeds: 42, 123, 2026.
- Trung binh 3 seed trong tung fold.

2. Tong hop 5 fold:

    F(c,m,s,k) = sum(F(f,c,m,s,k)) / 5

    SD = sqrt(sum((F_f - F_mean)^2) / (5 - 1))

- f: Fold.
- c: Cap phan loai.
- m: Model.
- s: Feature Selection.
- k: Kich thuoc panel.
- F: Macro F1.
- SD: Sample standard deviation.

3. Tong hop 7 cap:

    F_overall = sum(F_c) / 7
    F_min = min(F_c)

- Moi cap co trong so bang nhau.
- F_min la Macro F1 trung binh cua cap yeu nhat.

4. Muc tang theo kich thuoc panel:

    Delta_F = F(k2) - F(k1)
    Delta_F_pp = 100 * Delta_F
    Gain_100 = 100 * Delta_F / (k2 - k1)

- Delta_F_pp: muc tang tinh theo diem phan tram.
- Gain_100: muc tang Macro F1 tren 100 SNP bo sung.
- Khong gia dinh F tang don dieu theo K.

5. So sanh voi Random:

    Delta_random = F_FS - F_Random

- So sanh cung Fold, Cap, Model va K.
- Random la trung binh 3 seed trong tung fold.
- Sai so nhan dien hoa: 1e-12.
- So lan thang, hoa, thua chi mang tinh mo ta.

6. Kiem chung Baseline:

    SHA256(file_ML) = SHA256_baseline_ML

    F_baseline(c,m) = max(F_GST, F_In, F_MI)

- Kiem tra SHA256 tu protocol, khoa ML va manifest.
- Loc 84 cau hinh AIM tu 168 cau hinh ML.
- Giu 33 cau hinh AIM dong hang tot nhat.
- Doi chieu bang Baseline 9.1.
- Chon 28 Baseline dai dien.
- Uu tien SNP_mean nho nhat trong nhom dong hang.
- Neu SNP_mean bang nhau, sap xep theo ten Panel.

7. Sai so doi chieu:

    abs(a - b) <= atol + rtol * abs(b)

- a: Gia tri tai tao tu nguon da khoa.
- b: Gia tri trong bang can doi chieu.
- Khoa dinh danh: khop tuyet doi.
- So fold, SNP, mau: atol = 0, rtol = 0.
- Metric ML: atol = 1e-12, rtol = 0.
- Thoi gian: atol = 1e-10 giay, rtol = 1e-12.

Sai lech Baseline da quan sat:

- Metric ML: toi da 4.9960036108132e-13.
- Thoi gian train mean: 1.3837819778928e-12 s.
- Thoi gian train std: 4.60254057088605e-11 s.
- Total time mean: 1.808775351719305e-12 s.
- So luong SNP, fold, mau: khop tuyet doi.

Sai so rieng cho thoi gian khong duoc ap dung
cho metric ML hoac so luong SNP.

8. So sanh Baseline:

    Delta_baseline = F_FS - F_baseline
    Retention_pct = 100 * F_FS / F_baseline
    Reduction_pct = 100 * (1 - K / K_baseline)

- So sanh cung Cap va Model.
- K_baseline la SNP_mean cua Baseline dai dien.
- Khong co lap rieng anh huong cua Feature Selection.

9. Do on dinh:

    Range = max(F_f) - min(F_f)

- SD va Range danh gia bien dong hieu nang.
- Khong dong nhat voi do on dinh danh sach SNP.
- Random seed duoc phan tich rieng trong tung fold.

10. Pareto so bo:

    A dominates B neu:

        K_A <= K_B
        F_overall_A >= F_overall_B
        F_min_A >= F_min_B

    Va co it nhat mot bat dang thuc nghiem ngat.

- Toi thieu hoa K.
- Toi da hoa F_overall va F_min.
- Chi xet 220 cau hinh da khao sat.
- Khong dung Pareto so bo de loai bo FS.

11. Phuong phap:

- Kiem tra checkpoint 9.2d.
- Kiem tra 35 checkpoint Fold-Cap.
- Doi chieu 9100 cau hinh ML.
- Tinh lai tong hop Random, 5 fold va 7 cap.
- Kiem chung Baseline tu bang ML nguon.
- Phan tich hieu nang, kich thuoc, Random va do on dinh.
- Phan tich Pareto so bo.
- Luu 17 bang CSV va checkpoint.

12. Gia dinh:

- Khong doc genotype de phan tich.
- Khong tinh lai AIM, LD, MAC hoac FS.
- Khong huan luyen ML.
- Khong su dung held-out Test.
- Khong loai bo FS.
- Khong chon cau hinh cuoi cung.
- Development CV khong phai danh gia doc lap sau toi uu.
- Khong kiem dinh y nghia thong ke.
"""

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

import phase9_core as core


ROOT = core.ROOT

THU_MUC_NGUON = (
    core.FS_ROOT
    / "danh_gia_feature_selection"
    / "tong_hop"
)

THU_MUC_RA = (
    core.FS_ROOT
    / "phan_tich_feature_selection"
)

THU_MUC_THIET_KE = (
    core.PHASE9 / "00_thiet_ke"
)

FILE_CP = THU_MUC_NGUON / "checkpoint.json"

FILE_PROTOCOL = (
    THU_MUC_THIET_KE / "protocol.json"
)

FILE_MANIFEST = (
    THU_MUC_THIET_KE / "manifest_dau_vao.csv"
)

FILE_ML = (
    core.ML_ROOT
    / "tong_hop"
    / "tat_ca_model"
    / "tong_hop_5_fold.csv"
)

FILE_BASELINE = (
    THU_MUC_THIET_KE
    / "baseline_best_aim_by_cap_model.csv"
)

FILE_SCRIPT = Path(__file__).resolve()

FILE_CORE = Path(core.__file__).resolve()

SHA_CP = (
    "42b9e7304a4ee6f372865d1fdd2b7f2cd"
    "687c2dc9c1bfc6c04694ca23b74da8c"
)

SHA_PROTOCOL = (
    "d25d61b776b1f3c0acd1834162e45052b"
    "b9ed1a245241bcefdec208c5be6a401"
)

SHA_ML = (
    "556b059008a0714dce62d7f3b900efd147"
    "c15b7bbb1df1f0357f51624ab2a5d3"
)

CAC_K = [50, 100, 200, 500, 1000]

CAC_MODEL = ["KNN", "NB", "DT", "XGB"]

CAC_AIM = ["GST", "In", "MI"]

CAC_PANEL = [
    "Gabara5",
    "Kidd55",
    "Seldin128",
    "GST",
    "In",
    "MI"
]

CAC_FS = [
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
    "ANOVA_XGB_gain"
]

CAC_FS_SEED = [
    pp for pp in CAC_FS
    if pp != "Random"
] + [
    "Random_42",
    "Random_123",
    "Random_2026"
]

CAC_METRIC = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

KHOA_FOLD = [
    "Fold", "Cap", "Model",
    "Phuong_phap", "K"
]

KHOA_CAP = [
    "Cap", "Model", "Phuong_phap", "K"
]

KHOA_CHUNG = [
    "Model", "Phuong_phap", "K"
]

CAC_COT_KHOP_TUYET_DOI = {
    "So_fold",
    "SNP_mean",
    "SNP_min",
    "SNP_max",
    "So_mau_OOF",
    "So_cap",
    "K",
    "Fold"
}

SAI_SO_METRIC = 1e-12

SAI_SO_THOI_GIAN = 1e-10

SAI_SO_TUONG_DOI_THOI_GIAN = 1e-12

yeu_cau = core.yeu_cau


def doc_csv(file):

    return pd.read_csv(
        file,
        dtype={"Cap": str},
        encoding="utf-8-sig"
    )


def bam_file(cac_file):

    return {
        core.ten_file(file): core.sha256_file(file)
        for file in cac_file
    }


def kiem_tra_khong_gian(df, khoa, cac_gia_tri):

    yeu_cau(
        not df.duplicated(khoa).any(),
        f"Trung cau hinh: {khoa}"
    )

    thuc_te = set(
        df[khoa].itertuples(
            index=False,
            name=None
        )
    )

    ky_vong = set(product(*cac_gia_tri))

    yeu_cau(
        thuc_te == ky_vong,
        f"Khong gian cau hinh khong day du: {khoa}"
    )


def lay_sai_so(cot):

    if cot in CAC_COT_KHOP_TUYET_DOI:

        return 0.0, 0.0

    if (
        cot.startswith("Thoi_gian_")
        or cot == "total_time_mean_s"
    ):

        return (
            SAI_SO_THOI_GIAN,
            SAI_SO_TUONG_DOI_THOI_GIAN
        )

    return SAI_SO_METRIC, 0.0


def doi_chieu_bang(a, b, khoa, cac_cot):

    yeu_cau(
        not a.duplicated(khoa).any()
        and not b.duplicated(khoa).any(),
        "Trung khoa doi chieu"
    )

    a = a.sort_values(khoa).reset_index(drop=True)

    b = b.sort_values(khoa).reset_index(drop=True)

    yeu_cau(
        len(a) == len(b),
        "Sai so dong doi chieu"
    )

    for cot in khoa:

        yeu_cau(
            np.array_equal(
                a[cot].to_numpy(),
                b[cot].to_numpy()
            ),
            f"Sai khoa doi chieu: {cot}"
        )

    for cot in cac_cot:

        x = a[cot].to_numpy(dtype=np.float64)

        y = b[cot].to_numpy(dtype=np.float64)

        yeu_cau(
            np.isfinite(x).all()
            and np.isfinite(y).all(),
            f"Gia tri khong huu han: {cot}"
        )

        atol, rtol = lay_sai_so(cot)

        khop = np.isclose(
            x,
            y,
            atol=atol,
            rtol=rtol
        )

        if not khop.all():

            sai_lech = np.abs(x - y)

            raise ValueError(
                f"Sai gia tri doi chieu: {cot}; "
                f"So dong lech: {np.count_nonzero(~khop)}; "
                f"Sai lech max: {sai_lech.max():.15g}; "
                f"atol: {atol}; rtol: {rtol}"
            )


def doc_nguon():

    core.kiem_tra_sha(FILE_CP, SHA_CP)

    cp = core.doc_json(FILE_CP)

    ky_vong = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "So_to_hop_fold_cap": 35,
        "So_cau_hinh_ML": 9100,
        "So_cau_hinh_5_fold_13_FS": 1820,
        "So_cau_hinh_5_fold_11_FS": 1540,
        "So_cau_hinh_tong_hop_7_cap": 220,
        "Su_dung_test": False,
        "Da_tuning": False,
        "Tinh_lai_FS": False
    }

    for ten, gia_tri in ky_vong.items():

        yeu_cau(
            cp[ten] == gia_tri,
            f"Sai checkpoint 9.2d: {ten}"
        )

    for ten in [
        "SHA256_script",
        "SHA256_dau_ra",
        "SHA256_nguon",
        "SHA256_checkpoint"
    ]:

        core.kiem_tra_danh_sach_sha(cp[ten])

    yeu_cau(
        len(cp["SHA256_checkpoint"]) == 35,
        "Thieu checkpoint Fold-Cap"
    )

    cac_bang = []

    cac_fold_cap = set()

    tong_fit = 0

    tong_tai_su_dung = 0

    for ten in cp["SHA256_checkpoint"]:

        file = ROOT / ten

        cp_con = core.doc_json(file)

        yeu_cau(
            cp_con["Trang_thai"] == "DA_KIEM_CHUNG"
            and cp_con["So_cau_hinh_ML"] == 260
            and cp_con["Su_dung_test"] is False,
            f"Sai checkpoint: {ten}"
        )

        fold_cap = (
            int(cp_con["Fold"]),
            str(cp_con["Cap"])
        )

        yeu_cau(
            fold_cap not in cac_fold_cap,
            f"Trung checkpoint Fold-Cap: {fold_cap}"
        )

        cac_fold_cap.add(fold_cap)

        for khoa in [
            "SHA256_dau_ra",
            "SHA256_nguon",
            "SHA256_script"
        ]:

            core.kiem_tra_danh_sach_sha(
                cp_con[khoa]
            )

        tong_fit += cp_con["So_luot_fit_thuc_te"]

        tong_tai_su_dung += cp_con[
            "So_luot_fit_tai_su_dung"
        ]

        df = doc_csv(
            file.parent / "metrics_day_du.csv"
        )

        yeu_cau(
            len(df) == 260
            and (df["Fold"] == fold_cap[0]).all()
            and (df["Cap"] == fold_cap[1]).all(),
            f"Sai metrics Fold-Cap: {fold_cap}"
        )

        cac_bang.append(df)

    yeu_cau(
        cac_fold_cap == set(
            product(core.FOLDS, core.CAPS)
        ),
        "Khong day du checkpoint Fold-Cap"
    )

    yeu_cau(
        tong_fit == 9092
        and tong_tai_su_dung == 8,
        "Sai so luot fit"
    )

    df = pd.concat(
        cac_bang,
        ignore_index=True
    )

    kiem_tra_khong_gian(
        df,
        KHOA_FOLD,
        [
            core.FOLDS,
            core.CAPS,
            CAC_MODEL,
            CAC_FS_SEED,
            CAC_K
        ]
    )

    doi_chieu_bang(
        df,
        doc_csv(
            THU_MUC_NGUON
            / "metrics_9100_cau_hinh.csv"
        ),
        KHOA_FOLD,
        CAC_METRIC
    )

    gia_tri = df[CAC_METRIC].to_numpy()

    yeu_cau(
        np.isfinite(gia_tri).all()
        and (gia_tri >= 0).all()
        and (gia_tri <= 1).all(),
        "Metric khong hop le"
    )

    return df, cp


def tong_hop_random(df):

    mask = df["Phuong_phap"].str.startswith(
        "Random_"
    )

    khoa = ["Fold", "Cap", "Model", "K"]

    df_random = df.loc[mask]

    dem = df_random.groupby(khoa)[
        "Phuong_phap"
    ].nunique()

    yeu_cau(
        (dem == 3).all(),
        "Thieu Random seed"
    )

    df_tb = df_random.groupby(
        khoa,
        as_index=False
    )[CAC_METRIC].mean()

    df_tb["Phuong_phap"] = "Random"

    df_ra = pd.concat(
        [
            df.loc[
                ~mask,
                KHOA_FOLD + CAC_METRIC
            ],
            df_tb[KHOA_FOLD + CAC_METRIC]
        ],
        ignore_index=True
    )

    kiem_tra_khong_gian(
        df_ra,
        KHOA_FOLD,
        [
            core.FOLDS,
            core.CAPS,
            CAC_MODEL,
            CAC_FS,
            CAC_K
        ]
    )

    yeu_cau(
        len(df_ra) == 7700,
        "Sai tong hop Random"
    )

    doi_chieu_bang(
        df_ra,
        doc_csv(
            THU_MUC_NGUON
            / "metrics_random_trung_binh.csv"
        ),
        KHOA_FOLD,
        CAC_METRIC
    )

    return df_ra


def tong_hop_5_fold(df):

    cac_bang = []

    for key, g in df.groupby(
        KHOA_CAP,
        sort=False
    ):

        yeu_cau(
            len(g) == 5
            and set(g["Fold"]) == set(core.FOLDS),
            "Thieu Fold"
        )

        row = dict(zip(KHOA_CAP, key))

        for cot in CAC_METRIC:

            row[f"{cot}_mean"] = g[cot].mean()

            row[f"{cot}_std"] = g[cot].std(ddof=1)

        row["Macro_F1_min"] = g["Macro_F1"].min()

        row["Macro_F1_max"] = g["Macro_F1"].max()

        row["Macro_F1_range"] = (
            row["Macro_F1_max"]
            - row["Macro_F1_min"]
        )

        cac_bang.append(row)

    df_ra = pd.DataFrame(cac_bang)

    cac_cot = [
        f"{cot}_{hau_to}"
        for cot in CAC_METRIC
        for hau_to in ["mean", "std"]
    ] + [
        "Macro_F1_min",
        "Macro_F1_max"
    ]

    doi_chieu_bang(
        df_ra,
        doc_csv(
            THU_MUC_NGUON
            / "tong_hop_5_fold_11_FS.csv"
        ),
        KHOA_CAP,
        cac_cot
    )

    yeu_cau(
        len(df_ra) == 1540,
        "Sai tong hop 5 fold"
    )

    return df_ra


def tong_hop_7_cap(df):

    df_ra = df.groupby(
        KHOA_CHUNG,
        as_index=False
    ).agg(
        So_cap=("Cap", "nunique"),
        Macro_F1_overall=("Macro_F1_mean", "mean"),
        Macro_F1_min_cap=("Macro_F1_mean", "min"),
        Macro_F1_max_cap=("Macro_F1_mean", "max"),
        Macro_F1_std_cap=("Macro_F1_mean", "std"),
        SD_fold_trung_binh=("Macro_F1_std", "mean"),
        SD_fold_lon_nhat=("Macro_F1_std", "max")
    )

    yeu_cau(
        len(df_ra) == 220
        and (df_ra["So_cap"] == 7).all(),
        "Sai tong hop 7 cap"
    )

    doi_chieu_bang(
        df_ra,
        doc_csv(
            THU_MUC_NGUON
            / "tong_hop_7_cap.csv"
        ),
        KHOA_CHUNG,
        [
            "Macro_F1_overall",
            "Macro_F1_min_cap",
            "Macro_F1_max_cap",
            "Macro_F1_std_cap"
        ]
    )

    return df_ra


def xep_hang_cap(df):

    df = df.sort_values(
        [
            "Cap",
            "Model",
            "K",
            "Macro_F1_mean",
            "Macro_F1_std",
            "Phuong_phap"
        ],
        ascending=[
            True, True, True,
            False, True, True
        ]
    ).copy()

    df["Hang_FS"] = df.groupby(
        ["Cap", "Model", "K"]
    )["Macro_F1_mean"].rank(
        method="min",
        ascending=False
    ).astype(int)

    return df


def xep_hang_chung(df):

    df = df.sort_values(
        [
            "Model",
            "K",
            "Macro_F1_overall",
            "Macro_F1_min_cap",
            "Phuong_phap"
        ],
        ascending=[
            True, True, False, False, True
        ]
    ).copy()

    df["Hang_FS"] = df.groupby(
        ["Model", "K"]
    )["Macro_F1_overall"].rank(
        method="min",
        ascending=False
    ).astype(int)

    return df


def chon_tot_nhat(df, khoa):

    return df.sort_values(
        [
            "Macro_F1_mean",
            "K",
            "Macro_F1_std",
            "Model",
            "Phuong_phap"
        ],
        ascending=[
            False, True, True, True, True
        ]
    ).drop_duplicates(
        khoa
    ).reset_index(drop=True)


def tinh_muc_tang_k(df, khoa, cot_f1):

    cac_bang = []

    for key, g in df.groupby(
        khoa,
        sort=False
    ):

        g = g.sort_values("K")

        yeu_cau(
            g["K"].tolist() == CAC_K,
            "Thieu kich thuoc panel"
        )

        k = g["K"].to_numpy()

        f = g[cot_f1].to_numpy()

        for i in range(len(k) - 1):

            delta = f[i + 1] - f[i]

            row = dict(zip(khoa, key))

            row.update({
                "K_truoc": int(k[i]),
                "K_sau": int(k[i + 1]),
                "F1_truoc": float(f[i]),
                "F1_sau": float(f[i + 1]),
                "Delta_F1": float(delta),
                "Delta_F1_pp": float(100 * delta),
                "Gain_100_SNP": float(
                    100 * delta
                    / (k[i + 1] - k[i])
                )
            })

            cac_bang.append(row)

    return pd.DataFrame(cac_bang)


def so_sanh_random(df):

    khoa = ["Fold", "Cap", "Model", "K"]

    random = df.loc[
        df["Phuong_phap"] == "Random",
        khoa + ["Macro_F1"]
    ].rename(
        columns={"Macro_F1": "F1_Random"}
    )

    df_ra = df.loc[
        df["Phuong_phap"] != "Random"
    ].merge(
        random,
        on=khoa,
        how="left",
        validate="many_to_one"
    )

    yeu_cau(
        len(df_ra) == 7000
        and not df_ra["F1_Random"].isna().any(),
        "Sai so sanh Random"
    )

    df_ra["Delta_F1"] = (
        df_ra["Macro_F1"]
        - df_ra["F1_Random"]
    )

    delta = df_ra["Delta_F1"].to_numpy()

    df_ra["Ket_qua"] = np.where(
        delta > SAI_SO_METRIC,
        "Thang",
        np.where(
            delta < -SAI_SO_METRIC,
            "Thua",
            "Hoa"
        )
    )

    return df_ra


def tong_hop_so_sanh_random(df):

    df = df.copy()

    for ten in ["Thang", "Hoa", "Thua"]:

        df[ten] = (
            df["Ket_qua"] == ten
        ).astype(int)

    df_ra = df.groupby(
        ["Phuong_phap", "Model", "K"],
        as_index=False
    ).agg(
        So_so_sanh=("Fold", "size"),
        So_thang=("Thang", "sum"),
        So_hoa=("Hoa", "sum"),
        So_thua=("Thua", "sum"),
        Delta_F1_mean=("Delta_F1", "mean"),
        Delta_F1_min=("Delta_F1", "min"),
        Delta_F1_max=("Delta_F1", "max")
    )

    yeu_cau(
        len(df_ra) == 200
        and (df_ra["So_so_sanh"] == 35).all(),
        "Sai tong hop so sanh Random"
    )

    yeu_cau(
        (
            df_ra["So_thang"]
            + df_ra["So_hoa"]
            + df_ra["So_thua"]
            == df_ra["So_so_sanh"]
        ).all(),
        "Sai tong so thang hoa thua"
    )

    df_ra["Ty_le_thang_pct"] = (
        100 * df_ra["So_thang"]
        / df_ra["So_so_sanh"]
    )

    return df_ra


def phan_tich_do_on_dinh(df):

    df_ra = df[
        KHOA_CAP + [
            "Macro_F1_mean",
            "Macro_F1_std",
            "Macro_F1_min",
            "Macro_F1_max",
            "Macro_F1_range"
        ]
    ].copy()

    return df_ra.sort_values(
        [
            "Cap",
            "Model",
            "K",
            "Macro_F1_std",
            "Macro_F1_mean"
        ],
        ascending=[
            True, True, True, True, False
        ]
    )


def phan_tich_random_seed(df):

    df = df.loc[
        df["Phuong_phap"].str.startswith("Random_")
    ].copy()

    df_ra = df.groupby(
        ["Fold", "Cap", "Model", "K"],
        as_index=False
    ).agg(
        So_seed=("Phuong_phap", "nunique"),
        Macro_F1_mean_seed=("Macro_F1", "mean"),
        Macro_F1_std_seed=("Macro_F1", "std"),
        Macro_F1_min_seed=("Macro_F1", "min"),
        Macro_F1_max_seed=("Macro_F1", "max")
    )

    df_ra["Macro_F1_range_seed"] = (
        df_ra["Macro_F1_max_seed"]
        - df_ra["Macro_F1_min_seed"]
    )

    yeu_cau(
        len(df_ra) == 700
        and (df_ra["So_seed"] == 3).all(),
        "Sai phan tich Random seed"
    )

    return df_ra


def doc_baseline(khoa_ml):

    core.kiem_tra_sha(
        FILE_PROTOCOL,
        SHA_PROTOCOL
    )

    protocol = core.doc_json(FILE_PROTOCOL)

    yeu_cau(
        protocol["SHA256_baseline_ML"] == SHA_ML,
        "Sai SHA256 Baseline trong protocol"
    )

    yeu_cau(
        protocol["Kiem_soat_leakage"][
            "Su_dung_Test_Phan9"
        ] is False,
        "Sai trang thai Test trong protocol"
    )

    core.kiem_tra_sha(FILE_ML, SHA_ML)

    ten_ml = core.ten_file(FILE_ML)

    sha_khoa_ml = core.tim_sha(
        khoa_ml,
        ten_ml
    )

    yeu_cau(
        sha_khoa_ml == SHA_ML,
        "SHA256 bang ML khong khop khoa ML"
    )

    manifest = doc_csv(FILE_MANIFEST)

    yeu_cau(
        manifest.columns.tolist() == [
            "Duong_dan",
            "Dung_luong_byte",
            "SHA256",
            "Trang_thai"
        ],
        "Sai schema manifest 9.1"
    )

    dong = manifest.loc[
        manifest["Duong_dan"] == ten_ml
    ]

    yeu_cau(
        len(dong) == 1,
        "Khong xac dinh duoc bang ML trong manifest"
    )

    dong = dong.iloc[0]

    yeu_cau(
        dong["SHA256"] == SHA_ML
        and dong["Trang_thai"] == "OK"
        and int(dong["Dung_luong_byte"])
        == FILE_ML.stat().st_size,
        "Bang ML khong khop manifest"
    )

    df = doc_csv(FILE_ML)

    khoa = ["Cap", "Model", "Panel"]

    cac_cot_bat_buoc = khoa + [
        "So_fold",
        "SNP_mean",
        "Macro_F1_mean",
        "Macro_F1_std",
        "Thoi_gian_train_s_mean",
        "Thoi_gian_predict_s_mean"
    ]

    yeu_cau(
        set(cac_cot_bat_buoc).issubset(df.columns),
        f"Sai schema bang ML: {df.columns.tolist()}"
    )

    kiem_tra_khong_gian(
        df,
        khoa,
        [
            core.CAPS,
            CAC_MODEL,
            CAC_PANEL
        ]
    )

    yeu_cau(
        len(df) == 168
        and (df["So_fold"] == 5).all(),
        "Sai bang ML Benchmark"
    )

    df_aim = df.loc[
        df["Panel"].isin(CAC_AIM)
    ].copy()

    kiem_tra_khong_gian(
        df_aim,
        khoa,
        [
            core.CAPS,
            CAC_MODEL,
            CAC_AIM
        ]
    )

    yeu_cau(
        len(df_aim) == 84,
        "Sai so cau hinh AIM Baseline"
    )

    f1_max = df_aim.groupby(
        ["Cap", "Model"]
    )["Macro_F1_mean"].transform("max")

    df_best = df_aim.loc[
        np.isclose(
            df_aim["Macro_F1_mean"],
            f1_max,
            rtol=0,
            atol=SAI_SO_METRIC
        )
    ].copy()

    yeu_cau(
        len(df_best) == 33,
        "Sai so cau hinh Baseline dong hang"
    )

    df_cu = doc_csv(FILE_BASELINE)

    yeu_cau(
        df_cu.shape == (33, 28),
        "Sai kich thuoc bang Baseline 9.1"
    )

    yeu_cau(
        not df_cu.duplicated(khoa).any(),
        "Trung cau hinh Baseline"
    )

    # Tai tao cot thoi gian tong hop tu nguon ML.

    df_best["total_time_mean_s"] = (
        df_best["Thoi_gian_train_s_mean"]
        + df_best["Thoi_gian_predict_s_mean"]
    )

    yeu_cau(
        set(df_cu.columns).issubset(df_best.columns),
        "Bang Baseline co cot khong xac dinh"
    )

    # Doi chieu toan bo 25 cot so.
    # Sai so duoc chon rieng theo tung nhom dai luong.

    doi_chieu_bang(
        df_best,
        df_cu,
        khoa,
        [
            cot for cot in df_cu.columns
            if cot not in khoa
        ]
    )

    df_best = df_best[
        df_cu.columns.tolist()
    ].copy()

    df_dong_hang = df_best.groupby(
        ["Cap", "Model"],
        as_index=False
    ).agg(
        So_AIM_dong_hang=("Panel", "size"),
        AIM_dong_hang=(
            "Panel",
            lambda x: "|".join(sorted(x))
        )
    )

    df_dai_dien = df_best.sort_values(
        [
            "Cap",
            "Model",
            "SNP_mean",
            "Panel"
        ],
        ascending=True
    ).drop_duplicates(
        ["Cap", "Model"]
    ).copy()

    df_dai_dien = df_dai_dien.merge(
        df_dong_hang,
        on=["Cap", "Model"],
        validate="one_to_one"
    )

    kiem_tra_khong_gian(
        df_dai_dien,
        ["Cap", "Model"],
        [
            core.CAPS,
            CAC_MODEL
        ]
    )

    yeu_cau(
        len(df_dai_dien) == 28,
        "Sai so Baseline dai dien"
    )

    baseline = df_dai_dien[
        [
            "Cap",
            "Model",
            "Panel",
            "Macro_F1_mean",
            "SNP_mean",
            "So_AIM_dong_hang",
            "AIM_dong_hang"
        ]
    ].rename(
        columns={
            "Panel": "Baseline_AIM",
            "Macro_F1_mean": "Baseline_F1",
            "SNP_mean": "Baseline_SNP_mean"
        }
    )

    yeu_cau(
        np.isfinite(
            baseline[
                [
                    "Baseline_F1",
                    "Baseline_SNP_mean"
                ]
            ].to_numpy()
        ).all()
        and (baseline["Baseline_F1"] > 0).all()
        and (baseline["Baseline_F1"] <= 1).all()
        and (baseline["Baseline_SNP_mean"] > 0).all(),
        "Gia tri Baseline khong hop le"
    )

    return df_best, baseline


def so_sanh_baseline(df, baseline):

    df_ra = df.merge(
        baseline,
        on=["Cap", "Model"],
        how="left",
        validate="many_to_one"
    )

    yeu_cau(
        len(df_ra) == 1540
        and not df_ra["Baseline_F1"].isna().any(),
        "Sai anh xa Baseline"
    )

    df_ra["Delta_F1_baseline"] = (
        df_ra["Macro_F1_mean"]
        - df_ra["Baseline_F1"]
    )

    df_ra["Delta_F1_baseline_pp"] = (
        100 * df_ra["Delta_F1_baseline"]
    )

    df_ra["Retention_pct"] = (
        100 * df_ra["Macro_F1_mean"]
        / df_ra["Baseline_F1"]
    )

    df_ra["Reduction_SNP_pct"] = (
        100 * (
            1 - df_ra["K"]
            / df_ra["Baseline_SNP_mean"]
        )
    )

    return df_ra


def phan_tich_pareto(df):

    df = df.reset_index(drop=True).copy()

    k = df["K"].to_numpy()

    f = df["Macro_F1_overall"].to_numpy()

    f_min = df["Macro_F1_min_cap"].to_numpy()

    dem = np.zeros(
        len(df),
        dtype=np.int64
    )

    for i in range(len(df)):

        khong_kem = (
            (k <= k[i])
            & (f >= f[i])
            & (f_min >= f_min[i])
        )

        tot_hon = (
            (k < k[i])
            | (f > f[i])
            | (f_min > f_min[i])
        )

        dem[i] = np.count_nonzero(
            khong_kem & tot_hon
        )

    df["So_cau_hinh_chi_phoi"] = dem

    df["Pareto"] = dem == 0

    yeu_cau(
        df["Pareto"].any(),
        "Khong tim thay Pareto"
    )

    return df.sort_values(
        [
            "K",
            "Macro_F1_overall",
            "Macro_F1_min_cap"
        ],
        ascending=[
            True, False, False
        ]
    ).reset_index(drop=True)


def luu_ket_qua(cac_bang, sha_nguon):

    thu_muc = core.ensure_dir(THU_MUC_RA)

    cac_file = []

    so_dong = {}

    for ten, df in cac_bang.items():

        file = thu_muc / ten

        df.to_csv(
            file,
            index=False,
            encoding="utf-8-sig"
        )

        df_luu = doc_csv(file)

        yeu_cau(
            df_luu.shape == df.shape
            and df_luu.columns.tolist()
            == df.columns.tolist(),
            f"Sai bang da luu: {ten}"
        )

        # Kiem tra lai gia tri sau khi doc CSV.

        for cot in df.columns:

            if pd.api.types.is_numeric_dtype(df[cot]):

                x = df[cot].to_numpy(dtype=np.float64)

                y = df_luu[cot].to_numpy(dtype=np.float64)

                atol, rtol = lay_sai_so(cot)

                yeu_cau(
                    np.allclose(
                        x,
                        y,
                        atol=atol,
                        rtol=rtol
                    ),
                    f"Sai gia tri CSV: {ten}, {cot}"
                )

            else:

                yeu_cau(
                    np.array_equal(
                        df[cot].astype(str).to_numpy(),
                        df_luu[cot].astype(str).to_numpy()
                    ),
                    f"Sai gia tri CSV: {ten}, {cot}"
                )

        cac_file.append(file)

        so_dong[ten] = len(df)

    file_cp = thu_muc / "checkpoint.json"

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2e",
        "So_fold": 5,
        "So_cap": 7,
        "So_phuong_phap_FS": 11,
        "So_model": 4,
        "Khao_sat_K": CAC_K,
        "So_cau_hinh_nguon": 9100,
        "So_cau_hinh_sau_random": 7700,
        "So_cau_hinh_5_fold": 1540,
        "So_cau_hinh_7_cap": 220,
        "So_cau_hinh_ML_baseline": 168,
        "So_cau_hinh_AIM_baseline": 84,
        "So_baseline_dong_hang": 33,
        "So_baseline_dai_dien": 28,
        "Baseline_kiem_chung_tu_ML_nguon": True,
        "So_cot_so_baseline_doi_chieu": 25,
        "Quy_tac_baseline_dong_hang": (
            "Min SNP_mean, sau do Panel"
        ),
        "Sai_so_doi_chieu": {
            "So_luong_atol": 0.0,
            "So_luong_rtol": 0.0,
            "Metric_atol": SAI_SO_METRIC,
            "Metric_rtol": 0.0,
            "Thoi_gian_atol": SAI_SO_THOI_GIAN,
            "Thoi_gian_rtol": (
                SAI_SO_TUONG_DOI_THOI_GIAN
            )
        },
        "So_cau_hinh_Pareto": len(
            cac_bang["pareto_so_bo.csv"]
        ),
        "So_file_CSV": len(cac_file),
        "So_dong_tung_bang": so_dong,
        "So_luot_fit_ML_moi": 0,
        "Su_dung_test": False,
        "Doc_genotype": False,
        "Loai_bo_FS": False,
        "Da_chon_cau_hinh_cuoi_cung": False,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file(cac_file)
    }

    core.save_json(file_cp, cp)

    return file_cp


def in_bang(ten, df, cac_cot=None):

    print(f"\n{ten}:")

    if cac_cot is not None:

        df = df[cac_cot]

    print(
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


def main():

    cac_khoa = core.doc_khoa()

    file_cp_cu = THU_MUC_RA / "checkpoint.json"

    if file_cp_cu.exists():

        cp_cu = core.doc_json(file_cp_cu)

        yeu_cau(
            cp_cu["Trang_thai"] == "DA_KIEM_CHUNG"
            and cp_cu["Buoc"] == "9.2e",
            "Sai checkpoint phan tich"
        )

        for ten in [
            "SHA256_nguon",
            "SHA256_script",
            "SHA256_dau_ra"
        ]:

            core.kiem_tra_danh_sach_sha(
                cp_cu[ten]
            )

        print("Checkpoint 9.2e: OK")

        return

    df_goc, cp_nguon = doc_nguon()

    df_fold = tong_hop_random(df_goc)

    df_cap = tong_hop_5_fold(df_fold)

    df_chung = tong_hop_7_cap(df_cap)

    df_baseline_dong_hang, baseline = doc_baseline(
        cac_khoa["ml"]
    )

    df_hang_cap = xep_hang_cap(df_cap)

    df_hang_chung = xep_hang_chung(df_chung)

    df_best_cap = chon_tot_nhat(
        df_cap,
        ["Cap"]
    )

    df_best_cap_fs = chon_tot_nhat(
        df_cap,
        ["Cap", "Phuong_phap"]
    )

    df_tang_cap = tinh_muc_tang_k(
        df_cap,
        ["Cap", "Model", "Phuong_phap"],
        "Macro_F1_mean"
    )

    df_tang_chung = tinh_muc_tang_k(
        df_chung,
        ["Model", "Phuong_phap"],
        "Macro_F1_overall"
    )

    df_tang_500_1000 = df_tang_chung.loc[
        (df_tang_chung["K_truoc"] == 500)
        & (df_tang_chung["K_sau"] == 1000)
    ].sort_values(
        "Delta_F1",
        ascending=False
    )

    df_random = so_sanh_random(df_fold)

    df_random_th = tong_hop_so_sanh_random(
        df_random
    )

    df_on_dinh = phan_tich_do_on_dinh(df_cap)

    df_seed = phan_tich_random_seed(df_goc)

    df_baseline = so_sanh_baseline(
        df_cap,
        baseline
    )

    df_pareto = phan_tich_pareto(df_chung)

    df_pareto_tot = df_pareto.loc[
        df_pareto["Pareto"]
    ].copy()

    df_duong_cong = df_chung.pivot(
        index=["Model", "Phuong_phap"],
        columns="K",
        values="Macro_F1_overall"
    ).reset_index()

    df_duong_cong.columns = [
        f"K_{cot}"
        if isinstance(cot, (int, np.integer))
        else str(cot)
        for cot in df_duong_cong.columns
    ]

    cac_bang = {
        "xep_hang_FS_theo_cap.csv":
            df_hang_cap,

        "xep_hang_FS_7_cap.csv":
            df_hang_chung,

        "cau_hinh_tot_nhat_theo_cap.csv":
            df_best_cap,

        "cau_hinh_tot_nhat_theo_cap_FS.csv":
            df_best_cap_fs,

        "duong_cong_F1_theo_K.csv":
            df_duong_cong,

        "muc_tang_K_theo_cap.csv":
            df_tang_cap,

        "muc_tang_K_7_cap.csv":
            df_tang_chung,

        "muc_tang_500_1000.csv":
            df_tang_500_1000,

        "so_sanh_random_theo_fold.csv":
            df_random,

        "tong_hop_so_sanh_random.csv":
            df_random_th,

        "do_on_dinh_5_fold.csv":
            df_on_dinh,

        "do_nhay_seed_trong_fold.csv":
            df_seed,

        "baseline_dong_hang.csv":
            df_baseline_dong_hang,

        "baseline_dai_dien.csv":
            baseline,

        "so_sanh_baseline.csv":
            df_baseline,

        "pareto_toan_bo.csv":
            df_pareto,

        "pareto_so_bo.csv":
            df_pareto_tot
    }

    so_dong_ky_vong = {
        "xep_hang_FS_theo_cap.csv": 1540,
        "xep_hang_FS_7_cap.csv": 220,
        "cau_hinh_tot_nhat_theo_cap.csv": 7,
        "cau_hinh_tot_nhat_theo_cap_FS.csv": 77,
        "duong_cong_F1_theo_K.csv": 44,
        "muc_tang_K_theo_cap.csv": 1232,
        "muc_tang_K_7_cap.csv": 176,
        "muc_tang_500_1000.csv": 44,
        "so_sanh_random_theo_fold.csv": 7000,
        "tong_hop_so_sanh_random.csv": 200,
        "do_on_dinh_5_fold.csv": 1540,
        "do_nhay_seed_trong_fold.csv": 700,
        "baseline_dong_hang.csv": 33,
        "baseline_dai_dien.csv": 28,
        "so_sanh_baseline.csv": 1540,
        "pareto_toan_bo.csv": 220
    }

    for ten, n in so_dong_ky_vong.items():

        yeu_cau(
            len(cac_bang[ten]) == n,
            f"Sai so dong: {ten}"
        )

    yeu_cau(
        len(cac_bang) == 17,
        "Sai so bang phan tich"
    )

    sha_nguon = bam_file([
        FILE_CP,
        FILE_PROTOCOL,
        FILE_ML,
        FILE_MANIFEST,
        FILE_BASELINE
    ])

    sha_nguon.update(
        cp_nguon["SHA256_dau_ra"]
    )

    sha_nguon.update(
        cp_nguon["SHA256_checkpoint"]
    )

    file_cp = luu_ket_qua(
        cac_bang,
        sha_nguon
    )

    print("Checkpoint Fold-Cap: 35/35")
    print("Metrics doi chieu: 9100/9100")
    print("Tong hop 5 fold: 1540/1540")
    print("Tong hop 7 cap: 220/220")
    print("SHA256 ML nguon: OK")
    print("Baseline AIM: 84/84")
    print("Baseline dong hang: 33/33")
    print("Baseline dai dien: 28/28")
    print("Doi chieu Baseline: 25/25 cot so")

    in_bang(
        "Cau hinh tot nhat theo cap",
        df_best_cap,
        [
            "Cap",
            "Model",
            "Phuong_phap",
            "K",
            "Macro_F1_mean",
            "Macro_F1_std"
        ]
    )

    in_bang(
        "Duong cong F1 - NB",
        df_duong_cong.loc[
            df_duong_cong["Model"] == "NB"
        ]
    )

    in_bang(
        "Muc tang 500 -> 1000 SNP - NB",
        df_tang_500_1000.loc[
            df_tang_500_1000["Model"] == "NB"
        ],
        [
            "Phuong_phap",
            "F1_truoc",
            "F1_sau",
            "Delta_F1_pp"
        ]
    )

    in_bang(
        "So sanh Random - NB - K1000",
        df_random_th.loc[
            (df_random_th["Model"] == "NB")
            & (df_random_th["K"] == 1000)
        ].sort_values(
            "Delta_F1_mean",
            ascending=False
        ),
        [
            "Phuong_phap",
            "So_thang",
            "So_hoa",
            "So_thua",
            "Delta_F1_mean"
        ]
    )

    in_bang(
        "ANOVA_XGB_gain - NB - K1000 so voi Baseline",
        df_baseline.loc[
            (
                df_baseline["Phuong_phap"]
                == "ANOVA_XGB_gain"
            )
            & (df_baseline["Model"] == "NB")
            & (df_baseline["K"] == 1000)
        ],
        [
            "Cap",
            "Baseline_AIM",
            "Baseline_F1",
            "Macro_F1_mean",
            "Delta_F1_baseline_pp",
            "Reduction_SNP_pct"
        ]
    )

    in_bang(
        "Pareto so bo",
        df_pareto_tot,
        [
            "Model",
            "Phuong_phap",
            "K",
            "Macro_F1_overall",
            "Macro_F1_min_cap"
        ]
    )

    print(
        f"\nCau hinh Pareto: "
        f"{len(df_pareto_tot)}/220"
    )

    print(
        f"So bang phan tich: {len(cac_bang)}"
    )

    print("Luot fit ML moi: 0")

    print(
        "SHA256 checkpoint:",
        core.sha256_file(file_cp)
    )


if __name__ == "__main__":
    main()
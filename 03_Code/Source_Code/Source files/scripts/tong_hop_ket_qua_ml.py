
"""
Tong hop ket qua ML Benchmark de dua len GitHub.

1. Quy mo thuc nghiem

    N_train_run = M * C * P * F

    N_to_hop = M * C * P

Trong do:
    M = 4: KNN, NB, DT, XGB.
    C = 7: 5, 26, AFR, AMR, EAS, EUR, SAS.
    P = 6: Gabara5, Kidd55, Seldin128, GST, In, MI.
    F = 5: so fold Cross-validation.

2. Tong hop metric qua 5 fold

    Mean = sum(x_f) / F

    Std = sqrt(sum((x_f - Mean)^2) / (F - 1))

Trong do:
    x_f: gia tri metric cua fold f.
    Mean: gia tri trung binh qua 5 fold.
    Std: do lech chuan mau qua 5 fold.

3. Confusion Matrix va metric OOF

    Accuracy = sum(TP_i) / N

    Precision_i = TP_i / (TP_i + FP_i)

    Recall_i = TP_i / (TP_i + FN_i)

    F1_i = 2 * Precision_i * Recall_i
           / (Precision_i + Recall_i)

    Macro_Precision = sum(Precision_i) / K

    Macro_Recall = sum(Recall_i) / K

    Macro_F1 = sum(F1_i) / K

    Balanced_Accuracy = Macro_Recall

Trong do:
    K: so lop phan loai.
    N: tong so mau OOF.
    TP_i: so mau lop i duoc du doan dung.
    FP_i: so mau lop khac duoc du doan la lop i.
    FN_i: so mau lop i bi du doan sang lop khac.

    Neu mau so bang 0 thi metric tuong ung bang 0.

4. So sanh AIM va panel tham chieu

    Delta_F1 = Macro_F1_AIM - Macro_F1_Ref

    Delta_diem_phan_tram = Delta_F1 * 100

5. Thoi gian tinh toan

    T_train = sum(T_train_f)

    T_predict = sum(T_predict_f)

    T_total = T_train + T_predict

    T_predict_moi_mau_ms = T_predict / N_OOF * 1000

6. Thong ke SNP duoc su dung

    R_SNP_f = N_used_f / N_input_f * 100

    R_SNP_mean = sum(R_SNP_f) / F

    J(A, B) = |A giao B| / |A hop B|

Trong do:
    N_used_f: so SNP duoc cay su dung trong fold f.
    N_input_f: so SNP dau vao cua fold f.
    J: he so Jaccard giua hai tap SNP.

7. Phuong phap va gia dinh

    - Su dung ket qua Phan 8 da duoc khoa.
    - Kiem tra SHA256 file khoa ML Benchmark.
    - Kiem tra day du 840 luot huan luyen.
    - Tinh lai metric trung binh va do lech chuan.
    - Tinh lai metric OOF tu Confusion Matrix.
    - Doi chieu cac bang so sanh hieu nang.
    - Doi chieu thoi gian train va predict.
    - Doi chieu so SNP duoc su dung cua DT va XGB.
    - Giu nguyen cac bang thong ke nguon.
    - NaN trong cot khong ap dung cho model la hop le.
    - Khong huan luyen lai model.
    - Khong tuning hyperparameter.
    - Khong Feature Selection bo sung.
    - Khong chon model hoac panel toi uu.
    - Khong su dung tap Test.
    - Khong cong bo du doan theo tung SampleID.
    - CV la danh gia phat trien, khong phai Test cuoi cung.
"""

from pathlib import Path
from itertools import product
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[1]

thu_muc_ml = goc / "data/processed/ml_benchmark"

nguon = thu_muc_ml / "tong_hop"

tat_ca_model = nguon / "tat_ca_model"

source_code = (
    goc.parent
    / "BGA_GitHub"
    / "03_Code"
    / "Source_Code"
)

ket_qua = source_code / "Results/08_ML_Benchmark"

thu_muc_script = source_code / "Source files/scripts"

cac_model = ["KNN", "NB", "DT", "XGB"]

cac_cap = ["5", "26", "AFR", "AMR", "EAS", "EUR", "SAS"]

cac_fold = list(range(1, 6))

cac_aim = ["GST", "In", "MI"]

cac_ref = ["Gabara5", "Kidd55", "Seldin128"]

cac_panel = cac_ref + cac_aim

kich_thuoc_ref = {
    "Gabara5": 5,
    "Kidd55": 55,
    "Seldin128": 128
}

so_lop_theo_cap = {
    "5": 5,
    "26": 26,
    "AFR": 7,
    "AMR": 4,
    "EAS": 5,
    "EUR": 5,
    "SAS": 5
}

cac_metric = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

cot_khoa = ["Model", "Cap", "Panel"]

to_hop = list(
    product(cac_model, cac_cap, cac_panel)
)

to_hop_fold = list(
    product(cac_model, cac_cap, cac_panel, cac_fold)
)


def kiem_tra(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(file):

    with file.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def doc_csv(file):

    df = pd.read_csv(file)

    if "Cap" in df.columns:
        df["Cap"] = df["Cap"].astype(str)

    return df


def kiem_tra_to_hop(df, cot, du_kien, ten):

    thuc_te = set(
        df[cot].itertuples(
            index=False,
            name=None
        )
    )

    kiem_tra(
        len(df) == len(thuc_te),
        f"Trung to hop: {ten}"
    )

    kiem_tra(
        thuc_te == set(du_kien),
        f"Sai to hop: {ten}"
    )


def kiem_tra_gan_bang(a, b, ten, atol=2e-6):

    kiem_tra(
        np.allclose(
            a,
            b,
            atol=atol,
            rtol=0
        ),
        f"Sai gia tri: {ten}"
    )


def chia_an_toan(a, b):

    a = np.asarray(a, dtype=float)

    b = np.asarray(b, dtype=float)

    return np.divide(
        a,
        b,
        out=np.zeros_like(a),
        where=b != 0
    )


def tinh_metric_cm(cm):

    tp = np.diag(cm)

    so_that = cm.sum(axis=1)

    so_du_doan = cm.sum(axis=0)

    precision = chia_an_toan(tp, so_du_doan)

    recall = chia_an_toan(tp, so_that)

    f1 = chia_an_toan(
        2 * precision * recall,
        precision + recall
    )

    return {
        "Accuracy": tp.sum() / cm.sum(),
        "Balanced_Accuracy": recall.mean(),
        "Macro_Precision": precision.mean(),
        "Macro_Recall": recall.mean(),
        "Macro_F1": f1.mean()
    }


# 1. Kiem tra file khoa ML Benchmark

kiem_tra(
    source_code.is_dir(),
    "Khong tim thay Source_Code"
)

file_khoa = thu_muc_ml / "khoa_ml_benchmark.json"

kiem_tra(
    tinh_sha256(file_khoa)
    == "fcb90cc45726aaf4c74df9dd229f7ff9e5ed68737563c13e4a0f3bbe2ce538a9",
    "SHA256 khoa ML Benchmark khong khop"
)

with file_khoa.open(encoding="utf-8-sig") as f:
    khoa = json.load(f)

kiem_tra(
    khoa["Trang_thai"] == "DA_KHOA_KET_QUA",
    "ML Benchmark chua duoc khoa"
)

for cot, gia_tri in {
    "So_model": 4,
    "So_cap": 7,
    "So_panel": 6,
    "So_fold": 5,
    "So_ca_the_train": 2561,
    "So_luot_huan_luyen": 840,
    "So_to_hop_tong_hop": 168,
    "So_luot_du_doan_OOF": 184392,
    "So_checkpoint_da_kiem_toan": 845,
    "So_bang_thong_ke_da_kiem_toan": 15,
    "So_bang_tai_tinh_khop": 15,
    "So_file_da_kiem_toan": 4719
}.items():

    kiem_tra(
        khoa[cot] == gia_tri,
        f"Sai file khoa: {cot}"
    )

for cot in [
    "Scaling",
    "Feature_Selection_bo_sung",
    "Da_tuning",
    "Su_dung_test",
    "Da_chon_model_toi_uu",
    "Da_chon_phuong_phap_AIM_toi_uu",
    "Da_chon_cau_hinh_LD_toi_uu",
    "Da_chon_Feature_Selection_toi_uu",
    "Da_chon_kich_thuoc_panel_toi_uu",
    "Co_dinh_kich_thuoc_panel",
    "Fit_model_cuoi_cung",
    "Danh_gia_test_cuoi_cung"
]:

    kiem_tra(
        khoa[cot] is False,
        f"Sai trang thai: {cot}"
    )


# 2. Danh sach bang nguon

danh_sach_file = [
    (
        tat_ca_model / "metrics_theo_fold.csv",
        "01_Metrics",
        840
    ),
    (
        tat_ca_model / "tong_hop_5_fold.csv",
        "01_Metrics",
        168
    ),
    (
        tat_ca_model / "confusion_matrix_OOF.csv",
        "02_Confusion_Matrix",
        20184
    )
]

for ten, so_dong in {
    "aim_tot_nhat_theo_model.csv": 33,
    "macro_f1_4_model.csv": 42,
    "macro_f1_aim_tot_nhat.csv": 7,
    "so_sanh_5_metric.csv": 168,
    "so_sanh_aim_tham_chieu.csv": 252,
    "to_hop_tot_nhat_theo_cap.csv": 10
}.items():

    danh_sach_file.append((
        tat_ca_model / "so_sanh_hieu_nang" / ten,
        "03_So_sanh_hieu_nang",
        so_dong
    ))

for ten, so_dong in {
    "predict_mean_aim.csv": 7,
    "so_sanh_thoi_gian_aim_ref.csv": 252,
    "thoi_gian_theo_loai_panel.csv": 8,
    "thoi_gian_theo_to_hop.csv": 168,
    "tong_thoi_gian_theo_cap.csv": 28,
    "tong_thoi_gian_theo_model.csv": 4,
    "train_mean_aim.csv": 7
}.items():

    danh_sach_file.append((
        tat_ca_model / "so_sanh_thoi_gian" / ten,
        "04_So_sanh_thoi_gian",
        so_dong
    ))

danh_sach_file.extend([
    (
        nguon / "DT/thong_ke_snp_dt.csv",
        "05_Thong_ke_SNP",
        42
    ),
    (
        nguon / "XGB/thong_ke_snp_xgb.csv",
        "05_Thong_ke_SNP",
        42
    )
])


# 3. Doc bang va kiem tra SHA256 nguon

cac_bang = {}

sha_nguon = khoa["SHA256_nguon"]

so_sha_nguon = 0

for file, thu_muc, so_dong in danh_sach_file:

    df = doc_csv(file)

    kiem_tra(
        len(df) == so_dong,
        f"Sai so dong: {file.name}"
    )

    kiem_tra(
        not df.duplicated().any(),
        f"Trung dong: {file.name}"
    )

    if file.name != "metrics_theo_fold.csv":

        kiem_tra(
            not df.isna().any().any(),
            f"Co gia tri thieu: {file.name}"
        )

    duong_dan = file.relative_to(goc).as_posix()

    if duong_dan in sha_nguon:

        kiem_tra(
            tinh_sha256(file) == sha_nguon[duong_dan],
            f"SHA256 khong khop: {duong_dan}"
        )

        so_sha_nguon += 1

    cac_bang[file.name] = df


metrics = cac_bang["metrics_theo_fold.csv"]

tong_hop = cac_bang["tong_hop_5_fold.csv"]

cm_oof = cac_bang["confusion_matrix_OOF.csv"]


# 4. Kiem tra 840 luot huan luyen

kiem_tra_to_hop(
    metrics,
    cot_khoa + ["Fold"],
    to_hop_fold,
    "Metrics theo fold"
)

cot_bat_buoc = [
    "So_train",
    "So_validation",
    "So_SNP",
    "So_lop",
    "Missing_train",
    "Missing_validation",
    "Thoi_gian_train_s",
    "Thoi_gian_predict_s"
] + cac_metric

kiem_tra(
    np.isfinite(
        metrics[cot_bat_buoc].to_numpy(dtype=float)
    ).all(),
    "Metric bat buoc khong huu han"
)

kiem_tra(
    (metrics[cac_metric] >= 0).all().all()
    and (metrics[cac_metric] <= 1).all().all(),
    "Metric nam ngoai [0, 1]"
)

kiem_tra_gan_bang(
    metrics["Balanced_Accuracy"],
    metrics["Macro_Recall"],
    "Balanced Accuracy va Macro Recall"
)

kiem_tra(
    (
        metrics[
            ["So_train", "So_validation", "So_SNP"]
        ] > 0
    ).all().all(),
    "Sai kich thuoc du lieu ML"
)

kiem_tra(
    (
        metrics[
            [
                "Missing_train",
                "Missing_validation",
                "Thoi_gian_train_s",
                "Thoi_gian_predict_s"
            ]
        ] >= 0
    ).all().all(),
    "Gia tri am trong metrics"
)

kiem_tra(
    (
        metrics["So_lop"]
        == metrics["Cap"].map(so_lop_theo_cap)
    ).all(),
    "Sai so lop phan loai"
)

for panel, so_snp in kich_thuoc_ref.items():

    df = metrics[metrics["Panel"] == panel]

    kiem_tra(
        (df["So_SNP"] == so_snp).all(),
        f"Sai kich thuoc panel {panel}"
    )

aim = metrics[metrics["Panel"].isin(cac_aim)]

kiem_tra(
    (
        aim[
            ["Missing_train", "Missing_validation"]
        ] == 0
    ).all().all(),
    "Phat sinh missing trong AIM"
)

for cap in ["5", "26"]:

    df = metrics[metrics["Cap"] == cap]

    kiem_tra(
        (
            df["So_train"] + df["So_validation"]
            == 2561
        ).all(),
        f"Sai so mau cap {cap}"
    )

for model in cac_model:

    df = metrics[metrics["Model"] == model]

    kiem_tra(
        len(df) == 210,
        f"Sai so luot huan luyen: {model}"
    )

# Kiem tra cac model dung cung kich thuoc du lieu

for cot in [
    "So_train",
    "So_validation",
    "So_SNP",
    "So_lop",
    "Missing_train",
    "Missing_validation"
]:

    kiem_tra(
        (
            metrics.groupby(
                ["Fold", "Cap", "Panel"]
            )[cot].nunique() == 1
        ).all(),
        f"Du lieu khong nhat quan giua model: {cot}"
    )


# 5. Tinh lai thong ke 5 fold

kiem_tra_to_hop(
    tong_hop,
    cot_khoa,
    to_hop,
    "Tong hop 5 fold"
)

kiem_tra(
    (tong_hop["So_fold"] == 5).all(),
    "Sai so fold"
)

cac_phep_tinh = {
    "SNP_mean": ("So_SNP", "mean"),
    "SNP_min": ("So_SNP", "min"),
    "SNP_max": ("So_SNP", "max"),
    "So_mau_OOF": ("So_validation", "sum")
}

for cot in cac_metric + [
    "Thoi_gian_train_s",
    "Thoi_gian_predict_s"
]:

    cac_phep_tinh[f"{cot}_mean"] = (cot, "mean")

    cac_phep_tinh[f"{cot}_std"] = (cot, "std")

tinh_lai = (
    metrics.groupby(cot_khoa, as_index=False)
    .agg(**cac_phep_tinh)
)

doi_chieu = tinh_lai.merge(
    tong_hop,
    on=cot_khoa,
    suffixes=("_tinh_lai", "_nguon"),
    validate="one_to_one"
)

for cot in cac_phep_tinh:

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_tinh_lai"],
        doi_chieu[f"{cot}_nguon"],
        cot,
        atol=1e-5
    )

tong_oof = int(tong_hop["So_mau_OOF"].sum())

kiem_tra(
    tong_oof == 184392,
    "Sai tong luot du doan OOF"
)


# 6. Tinh lai metric OOF tu Confusion Matrix

kiem_tra(
    not cm_oof.duplicated(
        cot_khoa + ["Nhan_that", "Nhan_du_doan"]
    ).any(),
    "Trung o Confusion Matrix"
)

kiem_tra(
    (cm_oof["So_ca_the"] >= 0).all()
    and (
        cm_oof["So_ca_the"] % 1 == 0
    ).all(),
    "Sai so ca the Confusion Matrix"
)

kiem_tra(
    cm_oof["So_ca_the"].sum() == tong_oof,
    "Sai tong mau Confusion Matrix"
)

cac_dong = []

for (model, cap, panel), df in cm_oof.groupby(cot_khoa):

    nhan_that = set(df["Nhan_that"])

    nhan_du_doan = set(df["Nhan_du_doan"])

    kiem_tra(
        nhan_that == nhan_du_doan,
        "Nhan Confusion Matrix khong khop"
    )

    cac_nhan = sorted(nhan_that)

    k = so_lop_theo_cap[cap]

    kiem_tra(
        len(cac_nhan) == k
        and len(df) == k * k,
        f"Sai kich thuoc CM: {model}/{cap}/{panel}"
    )

    cm = df.pivot(
        index="Nhan_that",
        columns="Nhan_du_doan",
        values="So_ca_the"
    ).reindex(
        index=cac_nhan,
        columns=cac_nhan
    ).to_numpy()

    kiem_tra(
        np.isfinite(cm).all()
        and (cm.sum(axis=1) > 0).all(),
        "Confusion Matrix khong hop le"
    )

    ket_qua_metric = tinh_metric_cm(cm)

    dong = {
        "Model": model,
        "Cap": cap,
        "Panel": panel,
        "So_mau_OOF": int(cm.sum())
    }

    for ten, gia_tri in ket_qua_metric.items():
        dong[f"{ten}_OOF"] = gia_tri

    cac_dong.append(dong)

metric_oof = pd.DataFrame(cac_dong)

kiem_tra_to_hop(
    metric_oof,
    cot_khoa,
    to_hop,
    "Metric OOF"
)

doi_chieu = metric_oof.merge(
    tong_hop,
    on=cot_khoa,
    suffixes=("_tinh_lai", "_nguon"),
    validate="one_to_one"
)

for cot in ["So_mau_OOF"] + [
    f"{m}_OOF" for m in cac_metric
]:

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_tinh_lai"],
        doi_chieu[f"{cot}_nguon"],
        cot
    )


# 7. Kiem tra bang so sanh 5 metric

so_sanh = cac_bang["so_sanh_5_metric.csv"]

kiem_tra_to_hop(
    so_sanh,
    cot_khoa,
    to_hop,
    "So sanh 5 metric"
)

cac_cot_so_sanh = [
    "So_fold",
    "SNP_mean",
    "SNP_min",
    "SNP_max"
]

for metric in cac_metric:

    cac_cot_so_sanh.extend([
        f"{metric}_mean",
        f"{metric}_std",
        f"{metric}_OOF"
    ])

doi_chieu = so_sanh.merge(
    tong_hop,
    on=cot_khoa,
    suffixes=("_so_sanh", "_nguon"),
    validate="one_to_one"
)

for cot in cac_cot_so_sanh:

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_so_sanh"],
        doi_chieu[f"{cot}_nguon"],
        cot
    )


# 8. Kiem tra Macro F1 cua 4 model

macro_f1 = cac_bang["macro_f1_4_model.csv"]

kiem_tra_to_hop(
    macro_f1,
    ["Cap", "Panel"],
    product(cac_cap, cac_panel),
    "Macro F1 4 model"
)

tinh_lai = tong_hop.pivot(
    index=["Cap", "Panel"],
    columns="Model",
    values="Macro_F1_mean"
).reset_index()

doi_chieu = macro_f1.merge(
    tinh_lai,
    on=["Cap", "Panel"],
    suffixes=("_nguon", "_tinh_lai"),
    validate="one_to_one"
)

for model in cac_model:

    kiem_tra_gan_bang(
        doi_chieu[f"{model}_nguon"],
        doi_chieu[f"{model}_tinh_lai"],
        f"Macro F1 {model}"
    )


# 9. Kiem tra AIM tot nhat

aim_tot_nhat = cac_bang["aim_tot_nhat_theo_model.csv"]

tong_hop_aim = tong_hop[
    tong_hop["Panel"].isin(cac_aim)
]

kiem_tra(
    aim_tot_nhat["Panel"].isin(cac_aim).all(),
    "Panel khong phai AIM"
)

kiem_tra(
    set(
        aim_tot_nhat[
            ["Model", "Cap"]
        ].itertuples(index=False, name=None)
    ) == set(product(cac_model, cac_cap)),
    "Thieu model hoac cap trong AIM tot nhat"
)

doi_chieu = aim_tot_nhat.merge(
    tong_hop_aim[
        cot_khoa + ["Macro_F1_mean"]
    ],
    on=cot_khoa,
    suffixes=("_nguon", "_goc"),
    validate="one_to_one"
)

kiem_tra_gan_bang(
    doi_chieu["Macro_F1_mean_nguon"],
    doi_chieu["Macro_F1_mean_goc"],
    "Macro F1 AIM tot nhat"
)

for (model, cap), df in tong_hop_aim.groupby(
    ["Model", "Cap"]
):

    max_f1 = df["Macro_F1_mean"].max()

    nhom = aim_tot_nhat[
        (aim_tot_nhat["Model"] == model)
        & (aim_tot_nhat["Cap"] == cap)
    ]

    kiem_tra_gan_bang(
        nhom["Macro_F1_mean"],
        max_f1,
        f"AIM tot nhat: {model}/{cap}"
    )

macro_aim = cac_bang["macro_f1_aim_tot_nhat.csv"]

kiem_tra_to_hop(
    macro_aim,
    ["Cap"],
    [(cap,) for cap in cac_cap],
    "Macro F1 AIM tot nhat"
)

tinh_lai = (
    tong_hop_aim.groupby(
        ["Cap", "Model"]
    )["Macro_F1_mean"]
    .max()
    .unstack()
    .reset_index()
)

doi_chieu = macro_aim.merge(
    tinh_lai,
    on="Cap",
    suffixes=("_nguon", "_tinh_lai"),
    validate="one_to_one"
)

for model in cac_model:

    kiem_tra_gan_bang(
        doi_chieu[f"{model}_nguon"],
        doi_chieu[f"{model}_tinh_lai"],
        f"Macro F1 AIM {model}"
    )


# 10. Kiem tra to hop tot nhat theo cap

tot_nhat = cac_bang["to_hop_tot_nhat_theo_cap.csv"]

kiem_tra(
    set(tot_nhat["Cap"]) == set(cac_cap),
    "Thieu cap trong bang tot nhat"
)

doi_chieu = tot_nhat.merge(
    tong_hop[
        cot_khoa + ["Macro_F1_mean"]
    ],
    on=cot_khoa,
    suffixes=("_nguon", "_goc"),
    validate="one_to_one"
)

kiem_tra_gan_bang(
    doi_chieu["Macro_F1_mean_nguon"],
    doi_chieu["Macro_F1_mean_goc"],
    "Macro F1 to hop tot nhat"
)

for cap in cac_cap:

    max_f1 = tong_hop.loc[
        tong_hop["Cap"] == cap,
        "Macro_F1_mean"
    ].max()

    kiem_tra_gan_bang(
        tot_nhat.loc[
            tot_nhat["Cap"] == cap,
            "Macro_F1_mean"
        ],
        max_f1,
        f"To hop tot nhat cap {cap}"
    )


# 11. So sanh AIM va Reference

so_sanh_ref = cac_bang[
    "so_sanh_aim_tham_chieu.csv"
]

cot_so_sanh_ref = [
    "Model",
    "Cap",
    "AIM",
    "Tham_chieu"
]

to_hop_ref = list(
    product(
        cac_model,
        cac_cap,
        cac_aim,
        cac_ref
    )
)

kiem_tra_to_hop(
    so_sanh_ref,
    cot_so_sanh_ref,
    to_hop_ref,
    "AIM va Reference"
)

tra_f1 = tong_hop.set_index(
    cot_khoa
)["Macro_F1_mean"].to_dict()

for _, dong in so_sanh_ref.iterrows():

    model = dong["Model"]

    cap = dong["Cap"]

    f1_aim = tra_f1[
        (model, cap, dong["AIM"])
    ]

    f1_ref = tra_f1[
        (model, cap, dong["Tham_chieu"])
    ]

    kiem_tra_gan_bang(
        dong["Macro_F1_AIM"],
        f1_aim,
        "Macro F1 AIM"
    )

    kiem_tra_gan_bang(
        dong["Macro_F1_Ref"],
        f1_ref,
        "Macro F1 Reference"
    )

    kiem_tra_gan_bang(
        dong["Delta_F1"],
        f1_aim - f1_ref,
        "Delta F1"
    )

    kiem_tra_gan_bang(
        dong["Delta_diem_phan_tram"],
        (f1_aim - f1_ref) * 100,
        "Delta diem phan tram",
        atol=1e-4
    )

so_aim_cao_hon = int(
    (so_sanh_ref["Delta_F1"] > 0).sum()
)

so_aim_bang = int(
    (so_sanh_ref["Delta_F1"] == 0).sum()
)

so_aim_thap_hon = int(
    (so_sanh_ref["Delta_F1"] < 0).sum()
)

kiem_tra(
    (so_aim_cao_hon, so_aim_bang, so_aim_thap_hon)
    == (245, 0, 7),
    "Sai ket qua so sanh AIM va Reference"
)


# 12. Kiem tra thoi gian theo to hop

thoi_gian = cac_bang[
    "thoi_gian_theo_to_hop.csv"
]

kiem_tra_to_hop(
    thoi_gian,
    cot_khoa,
    to_hop,
    "Thoi gian theo to hop"
)

cac_phep_tinh = {
    "So_fold": ("Fold", "count"),
    "SNP_mean": ("So_SNP", "mean"),
    "SNP_min": ("So_SNP", "min"),
    "SNP_max": ("So_SNP", "max"),
    "So_mau_OOF": ("So_validation", "sum"),
    "Train_mean_s": ("Thoi_gian_train_s", "mean"),
    "Train_std_s": ("Thoi_gian_train_s", "std"),
    "Train_total_s": ("Thoi_gian_train_s", "sum"),
    "Predict_mean_s": ("Thoi_gian_predict_s", "mean"),
    "Predict_std_s": ("Thoi_gian_predict_s", "std"),
    "Predict_total_s": ("Thoi_gian_predict_s", "sum")
}

tinh_lai = (
    metrics.groupby(cot_khoa, as_index=False)
    .agg(**cac_phep_tinh)
)

tinh_lai["Tong_thoi_gian_s"] = (
    tinh_lai["Train_total_s"]
    + tinh_lai["Predict_total_s"]
)

tinh_lai["Predict_moi_mau_ms"] = (
    tinh_lai["Predict_total_s"]
    / tinh_lai["So_mau_OOF"]
    * 1000
)

doi_chieu = tinh_lai.merge(
    thoi_gian,
    on=cot_khoa,
    suffixes=("_tinh_lai", "_nguon"),
    validate="one_to_one"
)

for cot in tinh_lai.columns:

    if cot in cot_khoa:
        continue

    kiem_tra_gan_bang(
        doi_chieu[f"{cot}_tinh_lai"],
        doi_chieu[f"{cot}_nguon"],
        cot,
        atol=1e-4
    )


# 13. Kiem tra tong thoi gian

metrics_time = metrics.copy()

metrics_time["Loai_panel"] = np.where(
    metrics_time["Panel"].isin(cac_aim),
    "AIM",
    "Tham_chieu"
)

for ten, cac_cot, du_kien in [
    (
        "tong_thoi_gian_theo_model.csv",
        ["Model"],
        [(m,) for m in cac_model]
    ),
    (
        "tong_thoi_gian_theo_cap.csv",
        ["Model", "Cap"],
        product(cac_model, cac_cap)
    ),
    (
        "thoi_gian_theo_loai_panel.csv",
        ["Model", "Loai_panel"],
        product(
            cac_model,
            ["AIM", "Tham_chieu"]
        )
    )
]:

    df = cac_bang[ten]

    kiem_tra_to_hop(
        df,
        cac_cot,
        du_kien,
        ten
    )

    tinh_lai = (
        metrics_time.groupby(
            cac_cot,
            as_index=False
        )
        .agg(
            So_luot=("Fold", "count"),
            Train_total_s=("Thoi_gian_train_s", "sum"),
            Predict_total_s=("Thoi_gian_predict_s", "sum")
        )
    )

    tinh_lai["Tong_thoi_gian_s"] = (
        tinh_lai["Train_total_s"]
        + tinh_lai["Predict_total_s"]
    )

    doi_chieu = tinh_lai.merge(
        df,
        on=cac_cot,
        suffixes=("_tinh_lai", "_nguon"),
        validate="one_to_one"
    )

    for cot in [
        "So_luot",
        "Train_total_s",
        "Predict_total_s",
        "Tong_thoi_gian_s"
    ]:

        kiem_tra_gan_bang(
            doi_chieu[f"{cot}_tinh_lai"],
            doi_chieu[f"{cot}_nguon"],
            f"{ten}: {cot}",
            atol=1e-3
        )


# 14. Kiem tra thoi gian trung binh AIM

for ten, cot in [
    ("train_mean_aim.csv", "Train_mean_s"),
    ("predict_mean_aim.csv", "Predict_mean_s")
]:

    df = cac_bang[ten]

    kiem_tra_to_hop(
        df,
        ["Cap"],
        [(cap,) for cap in cac_cap],
        ten
    )

    tinh_lai = (
        thoi_gian[
            thoi_gian["Panel"].isin(cac_aim)
        ]
        .groupby(["Cap", "Model"])[cot]
        .mean()
        .unstack()
        .reset_index()
    )

    doi_chieu = df.merge(
        tinh_lai,
        on="Cap",
        suffixes=("_nguon", "_tinh_lai"),
        validate="one_to_one"
    )

    for model in cac_model:

        kiem_tra_gan_bang(
            doi_chieu[f"{model}_nguon"],
            doi_chieu[f"{model}_tinh_lai"],
            f"{ten}: {model}",
            atol=1e-5
        )


# 15. So sanh thoi gian AIM va Reference

so_sanh_time = cac_bang[
    "so_sanh_thoi_gian_aim_ref.csv"
]

kiem_tra_to_hop(
    so_sanh_time,
    cot_so_sanh_ref,
    to_hop_ref,
    "So sanh thoi gian AIM Reference"
)

tra_time = thoi_gian.set_index(cot_khoa)

for _, dong in so_sanh_time.iterrows():

    model = dong["Model"]

    cap = dong["Cap"]

    a = tra_time.loc[
        (model, cap, dong["AIM"])
    ]

    b = tra_time.loc[
        (model, cap, dong["Tham_chieu"])
    ]

    for cot_nguon, gia_tri in {
        "SNP_mean_AIM": a["SNP_mean"],
        "SNP_mean_Ref": b["SNP_mean"],
        "Train_AIM_s": a["Train_mean_s"],
        "Train_Ref_s": b["Train_mean_s"],
        "Predict_AIM_s": a["Predict_mean_s"],
        "Predict_Ref_s": b["Predict_mean_s"]
    }.items():

        kiem_tra_gan_bang(
            dong[cot_nguon],
            gia_tri,
            cot_nguon,
            atol=1e-5
        )

    for cot_ty_le in [
        "Ty_le_train",
        "Ty_le_predict"
    ]:

        kiem_tra(
            np.isfinite(dong[cot_ty_le])
            and dong[cot_ty_le] >= 0,
            f"Sai ty le: {cot_ty_le}"
        )


# 16. Kiem tra SNP duoc su dung cua DT va XGB

for model, ten in [
    ("DT", "thong_ke_snp_dt.csv"),
    ("XGB", "thong_ke_snp_xgb.csv")
]:

    df = cac_bang[ten]

    kiem_tra_to_hop(
        df,
        ["Cap", "Panel"],
        product(cac_cap, cac_panel),
        ten
    )

    nhom = metrics[
        metrics["Model"] == model
    ].copy()

    kiem_tra(
        np.isfinite(
            nhom["So_SNP_su_dung"]
        ).all(),
        f"Thieu so SNP su dung: {model}"
    )

    kiem_tra(
        (nhom["So_SNP_su_dung"] >= 0).all()
        and (
            nhom["So_SNP_su_dung"]
            <= nhom["So_SNP"]
        ).all(),
        f"Sai so SNP su dung: {model}"
    )

    nhom["Ty_le_tinh_lai"] = (
        nhom["So_SNP_su_dung"]
        / nhom["So_SNP"]
        * 100
    )

    kiem_tra_gan_bang(
        nhom["Ty_le_tinh_lai"],
        nhom["Ty_le_SNP_su_dung_pct"],
        f"Ty le SNP: {model}",
        atol=1e-5
    )

    tinh_lai = (
        nhom.groupby(
            ["Cap", "Panel"],
            as_index=False
        )
        .agg(
            SNP_mean=("So_SNP_su_dung", "mean"),
            SNP_min=("So_SNP_su_dung", "min"),
            SNP_max=("So_SNP_su_dung", "max"),
            Ty_le_SNP_mean_pct=("Ty_le_tinh_lai", "mean")
        )
    )

    if model == "DT":

        do_sau = (
            nhom.groupby(
                ["Cap", "Panel"],
                as_index=False
            )
            .agg(
                Do_sau_mean=("Do_sau_cay", "mean")
            )
        )

        tinh_lai = tinh_lai.merge(
            do_sau,
            on=["Cap", "Panel"],
            validate="one_to_one"
        )

    if model == "XGB":

        kiem_tra(
            (df["Model"] == "XGB").all()
            and (df["So_fold"] == 5).all(),
            "Sai thong ke XGB"
        )

        snp_input = (
            nhom.groupby(
                ["Cap", "Panel"],
                as_index=False
            )
            .agg(
                SNP_input_mean=("So_SNP", "mean")
            )
        )

        tinh_lai = tinh_lai.merge(
            snp_input,
            on=["Cap", "Panel"],
            validate="one_to_one"
        )

    doi_chieu = tinh_lai.merge(
        df,
        on=["Cap", "Panel"],
        suffixes=("_tinh_lai", "_nguon"),
        validate="one_to_one"
    )

    for cot in tinh_lai.columns:

        if cot in ["Cap", "Panel"]:
            continue

        kiem_tra_gan_bang(
            doi_chieu[f"{cot}_tinh_lai"],
            doi_chieu[f"{cot}_nguon"],
            f"{model}: {cot}",
            atol=1e-5
        )

    kiem_tra(
        (df["SNP_giao_5_fold"] >= 0).all()
        and (
            df["SNP_giao_5_fold"]
            <= df["SNP_min"]
        ).all()
        and (
            df["SNP_hop_5_fold"]
            >= df["SNP_max"]
        ).all()
        and (
            df["Jaccard_mean"].between(0, 1)
        ).all(),
        f"Sai thong ke on dinh SNP: {model}"
    )


# 17. Tong hop quy mo ML Benchmark

tong_train_s = float(
    metrics["Thoi_gian_train_s"].sum()
)

tong_predict_s = float(
    metrics["Thoi_gian_predict_s"].sum()
)

tong_thoi_gian_s = tong_train_s + tong_predict_s

quy_mo = pd.DataFrame(
    [
        ("So_model", len(cac_model)),
        ("So_cap", len(cac_cap)),
        ("So_panel", len(cac_panel)),
        ("So_panel_tham_chieu", len(cac_ref)),
        ("So_panel_AIM", len(cac_aim)),
        ("So_fold", len(cac_fold)),
        ("So_metric", len(cac_metric)),
        ("So_ca_the_train", khoa["So_ca_the_train"]),
        ("So_luot_huan_luyen", len(metrics)),
        ("So_to_hop_5_fold", len(tong_hop)),
        ("So_luot_du_doan_OOF", tong_oof),
        ("So_dong_confusion_matrix", len(cm_oof)),
        ("So_so_sanh_AIM_Reference", len(so_sanh_ref)),
        ("So_AIM_cao_hon", so_aim_cao_hon),
        ("So_AIM_bang", so_aim_bang),
        ("So_AIM_thap_hon", so_aim_thap_hon),
        (
            "Ty_le_AIM_cao_hon_pct",
            so_aim_cao_hon / len(so_sanh_ref) * 100
        ),
        ("Tong_thoi_gian_train_s", tong_train_s),
        ("Tong_thoi_gian_predict_s", tong_predict_s),
        ("Tong_thoi_gian_s", tong_thoi_gian_s),
        ("Tong_thoi_gian_gio", tong_thoi_gian_s / 3600),
        ("So_checkpoint_da_kiem_toan", 845),
        ("So_file_da_kiem_toan", 4719),
        ("So_bang_thong_ke_da_kiem_toan", 15),
        ("So_bang_tai_tinh_khop", 15)
    ],
    columns=["Chi_tieu", "Gia_tri"]
)


# 18. Sao chep cac bang nguon

ket_qua.mkdir(
    parents=True,
    exist_ok=True
)

thu_muc_script.mkdir(
    parents=True,
    exist_ok=True
)

so_file_sao_chep = 0

for file, thu_muc, so_dong in danh_sach_file:

    dich = ket_qua / thu_muc

    dich.mkdir(
        parents=True,
        exist_ok=True
    )

    file_dich = dich / file.name

    shutil.copy2(file, file_dich)

    kiem_tra(
        tinh_sha256(file) == tinh_sha256(file_dich),
        f"Sao chep khong khop: {file.name}"
    )

    so_file_sao_chep += 1

quy_mo.to_csv(
    ket_qua / "tong_hop_quy_mo_ml.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.8f"
)


# 19. README

readme = """# 08. ML Benchmark

## Phạm vi

Đánh giá bốn mô hình KNN, NB, DT và XGB trên
bảy cấp phân loại và sáu panel SNP bằng
Group-aware Cross-validation gồm năm fold.

Các panel tham chiếu: Gabara5, Kidd55, Seldin128.

Các panel AIM: GST, In và MI.

Cấu hình AIM baseline:

- Top 1%.
- Cửa sổ LD 500 kb.
- Ngưỡng r² = 0,5.
- Chiến lược Union.
- Giữ toàn bộ SNP còn lại sau LD pruning.

## Quy mô

- 840 lượt huấn luyện.
- 168 tổ hợp tổng hợp qua năm fold.
- 184.392 lượt dự đoán Out-of-fold.
- 20.184 ô Confusion Matrix OOF.

## Metric

- Accuracy.
- Balanced Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1.

Macro F1 trung bình qua năm fold là metric chính
để so sánh kết quả benchmark.

## Cấu trúc kết quả

| Thư mục | Nội dung | Số bảng |
|---|---|---:|
| 01_Metrics | Metric theo fold và tổng hợp | 2 |
| 02_Confusion_Matrix | Confusion Matrix OOF | 1 |
| 03_So_sanh_hieu_nang | So sánh hiệu năng | 6 |
| 04_So_sanh_thoi_gian | Thời gian train và predict | 7 |
| 05_Thong_ke_SNP | SNP được DT và XGB sử dụng | 2 |

File tong_hop_quy_mo_ml.csv tổng hợp quy mô
và các kết quả kiểm chứng của Phần 8.

## Lưu ý

- Không sử dụng tập Test.
- Không tuning hyperparameter.
- Không thực hiện Scaling.
- Không thực hiện Feature Selection bổ sung.
- Missing genotype được xử lý bằng giá trị mode
  tính trên training tương ứng của từng fold.
- NaN ở các thuộc tính riêng của mô hình
  biểu thị thuộc tính không áp dụng.
- Các mô hình phân loại nội bộ superpopulation
  được đánh giá có điều kiện theo nhãn superpopulation thật.
- Kết quả nội bộ chưa phải kết quả Hierarchical Classification.
- Metric trung bình qua năm fold và metric OOF
  là hai cách tổng hợp khác nhau.
- Độ lệch chuẩn qua năm fold là thống kê mô tả,
  không phải khoảng tin cậy.
- Các panel AIM và panel tham chiếu có kích thước khác nhau.
- So sánh AIM và Reference chưa chứng minh ưu thế
  ở cùng kích thước panel hoặc ý nghĩa thống kê.
- Thời gian báo cáo chỉ gồm train và predict,
  không phải toàn bộ thời gian chạy pipeline.
- SNP được DT và XGB sử dụng không phải panel
  Feature Selection đã được tối ưu và kiểm chứng.
- Không sử dụng giao hoặc hợp SNP giữa các fold
  làm panel chung để đánh giá cross-validation.
- Cross-validation là đánh giá phát triển.
- Chưa lựa chọn model, AIM, LD, Feature Selection
  hoặc kích thước panel tối ưu cuối cùng.
- Không công bố dự đoán theo từng SampleID.
- Các bảng nguồn được sao chép nguyên trạng.
- Script tổng hợp được chạy từ dự án gốc.
  Bộ GitHub không chứa toàn bộ dữ liệu trung gian.
"""

(ket_qua / "README.md").write_text(
    readme,
    encoding="utf-8"
)

shutil.copy2(
    Path(__file__),
    thu_muc_script / Path(__file__).name
)


# 20. Bao cao

print("SHA256 khoa ML Benchmark: OK")

print(
    f"SHA256 bang nguon trong file khoa: "
    f"{so_sha_nguon}/18"
)

print(f"Metrics theo fold: {len(metrics)}/840 OK")

print(f"Tong hop 5 fold: {len(tong_hop)}/168 OK")

print(f"Confusion Matrix: {len(cm_oof):,} dong")

print(f"Metric OOF: {len(metric_oof)}/168 OK")

print(f"Tong luot du doan OOF: {tong_oof:,}")

print(
    f"AIM cao hon/bang/thap hon: "
    f"{so_aim_cao_hon}/{so_aim_bang}/{so_aim_thap_hon}"
)

print(
    f"Ty le AIM cao hon: "
    f"{so_aim_cao_hon / len(so_sanh_ref) * 100:.4f}%"
)

print("So sanh thoi gian: 7/7 bang OK")

print("Thong ke SNP DT/XGB: 42/42 moi model")

print(
    f"Tong thoi gian train: "
    f"{tong_train_s / 60:.4f} phut"
)

print(
    f"Tong thoi gian predict: "
    f"{tong_predict_s / 60:.4f} phut"
)

print(
    f"Tong thoi gian ML: "
    f"{tong_thoi_gian_s / 3600:.4f} gio"
)

print(f"SHA256 sao chep: {so_file_sao_chep}/18 OK")

print(f"So bang da xuat: {so_file_sao_chep + 1}")

print(f"Ket qua: {ket_qua}")

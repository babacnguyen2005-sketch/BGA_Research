"""
Danh gia cac panel AIM bang Categorical Naive Bayes.

Xac suat hau nghiem:

    P(y=c|x) = P(y=c)*P(x|y=c)/P(x)

Gia dinh doc lap co dieu kien:

    P(x|y=c) = product(P(x_j|y=c))

Laplace smoothing:

    P(x_j=g|y=c) = (N_cjg + alpha)/(N_c + 3*alpha)

c: Lop phan loai.
j: Chi so SNP.
g: Genotype dosage, gom 0, 1, 2.
N_cjg: So mau training thuoc lop c co genotype g tai SNP j.
N_c: So mau training thuoc lop c.
alpha: He so smoothing, bang 1.

Du doan:

    y_hat = argmax_c [
        log(P(y=c)) + sum(log(P(x_j|y=c)))
    ]

Macro-F1:

    F1_c = 2*Precision_c*Recall_c/(Precision_c + Recall_c)

    Macro_F1 = sum(F1_c)/C

C: So lop phan loai.

Tong hop Random:

    F_random = sum(F_seed)/3

Tong hop Cross-validation:

    F_cv = sum(F_fold)/5

Danh gia chung:

    F_overall = sum(F_cap)/7

Moi cap phan loai co trong so bang nhau.
Random duoc tinh trung binh 3 seed trong tung fold.

Moi panel khac nhau chi fit mot lan trong cung Fold-Cap.
Ket qua duoc anh xa lai toan bo cau hinh dung chung panel.

Giu nguyen hyperparameter cua NB trong ML Benchmark.
Khong impute, khong scaling, khong tinh lai FS va AIM.

Training va validation su dung dung CV da co dinh.
Cac model local su dung Superpopulation that de chia mau.

Luu checkpoint theo batch de co the tiep tuc khi gian doan.
Chi doc genotype cua panel dang danh gia.

Day la buoc sang loc panel bang NB, khong phai danh gia
day du tuong tac giua tat ca model va panel.
Khong su dung held-out Test.
"""

import argparse
import hashlib
import time

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from threadpoolctl import threadpool_limits

import phase9_core as core
import chuan_bi_panel_aim as aim


THU_MUC_AIM = core.PHASE9 / "02_so_sanh_aim"

THU_MUC_KE_HOACH = (
    THU_MUC_AIM / "ke_hoach_ml/tong_hop"
)

THU_MUC_RA = THU_MUC_AIM / "danh_gia_nb"

FILE_CP = THU_MUC_KE_HOACH / "checkpoint.json"

SHA_CP = (
    "cd31e2c6f1bbb3cdc5fb5d3e6f480b8d"
    "192fbfd5ea71a279d61e76dbdbede986"
)

FILE_SCRIPT = Path(__file__).resolve()

BATCH_SIZE = 100

CAC_K = [50, 100, 200, 500, 1000]

CAC_METRICS = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

KHOA_CAU_HINH = [
    "Top_pct",
    "Cua_so_kb",
    "Nguong_r2",
    "Chien_luoc",
    "AIM",
    "FS",
    "K"
]

yeu_cau = core.yeu_cau


def doc_csv(file):
    return pd.read_csv(
        file,
        dtype={
            "Cap": str,
            "SHA256_panel": str
        },
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def luu_csv(df, file):
    file_tam = file.with_suffix(".csv.tmp")

    df.to_csv(
        file_tam,
        index=False,
        encoding="utf-8-sig"
    )

    file_tam.replace(file)


def bam_file(cac_file):
    return {
        core.ten_file(file): core.sha256_file(file)
        for file in cac_file
    }


def bam_panel(cot):
    return hashlib.sha256(
        np.asarray(cot, dtype="<u4").tobytes()
    ).hexdigest()


def kiem_tra_dau_vao():
    core.doc_khoa()
    core.load_cv()

    core.kiem_tra_sha(FILE_CP, SHA_CP)

    cp = core.doc_json(FILE_CP)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Toan_bo"] is True
        and cp["So_to_hop_fold_cap"] == 35
        and cp["So_cau_hinh_ML"] == 491400
        and cp["So_luot_fit_sau_dedup"] == 268244
        and cp["Su_dung_test"] is False,
        "Sai checkpoint ke hoach ML"
    )

    for ten in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:
        core.kiem_tra_danh_sach_sha(cp[ten])

    file = THU_MUC_KE_HOACH / "ke_hoach_ml.csv"

    core.kiem_tra_file(
        file,
        cp["SHA256_dau_ra"]
    )

    df = doc_csv(file)

    df = df.loc[
        df["Model"] == "NB"
    ].copy()

    yeu_cau(
        len(df) == 67061
        and df["So_cau_hinh_dung_chung"].sum() == 122850
        and not df.duplicated(
            ["Fold", "Cap", "PanelID"]
        ).any(),
        "Sai ke hoach NB"
    )

    return df


def tao_model():
    return CategoricalNB(
        alpha=1.0,
        fit_prior=True,
        min_categories=3
    )


def tinh_metrics(y_that, y_du_doan, labels):
    return {
        "Accuracy": float(
            accuracy_score(y_that, y_du_doan)
        ),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y_that,
                y_du_doan
            )
        ),
        "Macro_Precision": float(
            precision_score(
                y_that,
                y_du_doan,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "Macro_Recall": float(
            recall_score(
                y_that,
                y_du_doan,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),
        "Macro_F1": float(
            f1_score(
                y_that,
                y_du_doan,
                labels=labels,
                average="macro",
                zero_division=0
            )
        )
    }


def doc_panel(fold, cap, ke_hoach_nb):
    ke_hoach, offsets, cols = aim.doc_ke_hoach(
        fold,
        cap
    )

    panel = ke_hoach.drop_duplicates(
        "PanelID"
    ).sort_values("PanelID").reset_index(drop=True)

    moc = ke_hoach_nb.loc[
        (ke_hoach_nb["Fold"] == fold)
        & (ke_hoach_nb["Cap"] == cap)
    ].sort_values("PanelID").reset_index(drop=True)

    yeu_cau(
        len(ke_hoach) == 3510
        and len(panel) == len(moc)
        and len(offsets) == len(panel) + 1
        and (ke_hoach["Trang_thai"] == "KHA_THI").all(),
        "Sai ke hoach panel"
    )

    for cot in ["PanelID", "K", "SHA256_panel"]:
        yeu_cau(
            np.array_equal(
                panel[cot].to_numpy(),
                moc[cot].to_numpy()
            ),
            f"Sai doi chieu panel: {cot}"
        )

    yeu_cau(
        np.array_equal(
            panel["PanelID"].to_numpy(),
            np.arange(len(panel))
        ),
        "PanelID khong lien tuc"
    )

    return ke_hoach, panel, offsets, cols


def tao_dau_vao_checkpoint(fold, cap):
    file_panel = (
        THU_MUC_AIM
        / f"fold{fold}"
        / cap
        / "checkpoint_panel.json"
    )

    return {
        "SHA256_nguon": bam_file([
            FILE_CP,
            file_panel
        ]),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            Path(core.__file__).resolve(),
            Path(aim.__file__).resolve()
        ]),
        "Hyperparameter": {
            "alpha": 1.0,
            "fit_prior": True,
            "min_categories": 3
        },
        "Model": "NB",
        "Fold": fold,
        "Cap": cap,
        "Su_dung_test": False
    }


def kiem_tra_batch(
    metrics,
    du_doan,
    panel,
    y_val,
    labels
):
    yeu_cau(
        len(metrics) == len(panel)
        and not metrics["PanelID"].duplicated().any()
        and set(metrics["PanelID"]) == set(panel["PanelID"])
        and du_doan.shape == (
            len(panel),
            len(y_val)
        ),
        "Sai kich thuoc batch"
    )

    yeu_cau(
        np.isin(du_doan, labels).all(),
        "Nhan du doan khong hop le"
    )

    metrics = metrics.sort_values(
        "PanelID"
    ).reset_index(drop=True)

    panel = panel.sort_values(
        "PanelID"
    ).reset_index(drop=True)

    for cot in ["PanelID", "K", "SHA256_panel"]:
        yeu_cau(
            np.array_equal(
                metrics[cot].to_numpy(),
                panel[cot].to_numpy()
            ),
            f"Sai batch: {cot}"
        )

    for i, row in enumerate(
        metrics.itertuples(index=False)
    ):
        kq = tinh_metrics(
            y_val,
            du_doan[i],
            labels
        )

        for ten in CAC_METRICS:
            yeu_cau(
                np.isclose(
                    getattr(row, ten),
                    kq[ten],
                    atol=1e-12,
                    rtol=0
                ),
                f"Sai metrics panel {row.PanelID}: {ten}"
            )

    return metrics


def xu_ly_batch(
    thu_muc,
    panel,
    offsets,
    cols,
    du_lieu,
    y_train,
    y_val,
    labels,
    dau_vao
):
    pid_dau = int(panel["PanelID"].iloc[0])
    pid_cuoi = int(panel["PanelID"].iloc[-1])

    ten_batch = f"batch_{pid_dau:05d}_{pid_cuoi:05d}"

    thu_muc_batch = core.ensure_dir(
        thu_muc / "batch" / ten_batch
    )

    file_metrics = thu_muc_batch / "metrics.csv"
    file_du_doan = thu_muc_batch / "du_doan.npy"
    file_cp = thu_muc_batch / "checkpoint.json"

    if file_cp.exists():
        cp = core.doc_json(file_cp)

        yeu_cau(
            cp["Trang_thai"] == "DA_KIEM_CHUNG"
            and cp["Dau_vao"] == dau_vao,
            f"Checkpoint khong tuong thich: {ten_batch}"
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_dau_ra"]
        )

        metrics = doc_csv(file_metrics)

        du_doan = np.load(
            file_du_doan,
            allow_pickle=False
        )

        metrics = kiem_tra_batch(
            metrics,
            du_doan,
            panel,
            y_val,
            labels
        )

        return metrics, file_cp, 0

    cac_dong = []

    du_doan = np.empty(
        (len(panel), len(y_val)),
        dtype=np.uint8
    )

    for i, row in enumerate(
        panel.itertuples(index=False)
    ):
        pid = int(row.PanelID)
        k = int(row.K)

        cot = cols[
            offsets[pid]:offsets[pid + 1]
        ]

        yeu_cau(
            len(cot) == k
            and (np.diff(cot) > 0).all()
            and bam_panel(cot) == row.SHA256_panel,
            f"Sai panel: {pid}"
        )

        t0 = time.perf_counter()

        X_train = core.load_training_matrix(
            du_lieu,
            cot
        )

        X_val = core.load_validation_matrix(
            du_lieu,
            cot
        )

        tg_doc = time.perf_counter() - t0

        yeu_cau(
            X_train.shape == (len(y_train), k)
            and X_val.shape == (len(y_val), k),
            f"Sai ma tran genotype: {pid}"
        )

        model = tao_model()

        t0 = time.perf_counter()

        model.fit(X_train, y_train)

        tg_train = time.perf_counter() - t0

        yeu_cau(
            np.array_equal(model.classes_, labels),
            "Sai danh sach lop cua model"
        )

        t0 = time.perf_counter()

        y_hat = model.predict(X_val)

        tg_predict = time.perf_counter() - t0

        du_doan[i] = y_hat

        dong = {
            "Fold": dau_vao["Fold"],
            "Cap": dau_vao["Cap"],
            "PanelID": pid,
            "K": k,
            "Model": "NB",
            "SHA256_panel": row.SHA256_panel,
            "So_mau_train": len(y_train),
            "So_mau_val": len(y_val),
            "So_lop": len(labels),
            "Thoi_gian_doc_s": tg_doc,
            "Thoi_gian_train_s": tg_train,
            "Thoi_gian_predict_s": tg_predict
        }

        dong.update(
            tinh_metrics(
                y_val,
                y_hat,
                labels
            )
        )

        cac_dong.append(dong)

        del X_train, X_val, model, y_hat

    metrics = pd.DataFrame(cac_dong)

    luu_csv(metrics, file_metrics)

    file_tam = file_du_doan.with_suffix(".npy.tmp")

    with open(file_tam, "wb") as f:
        np.save(
            f,
            du_doan,
            allow_pickle=False
        )

    file_tam.replace(file_du_doan)

    metrics_luu = doc_csv(file_metrics)

    du_doan_luu = np.load(
        file_du_doan,
        allow_pickle=False
    )

    yeu_cau(
        np.array_equal(du_doan, du_doan_luu),
        "Sai du doan sau khi luu"
    )

    metrics_luu = kiem_tra_batch(
        metrics_luu,
        du_doan_luu,
        panel,
        y_val,
        labels
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Dau_vao": dau_vao,
        "PanelID_dau": pid_dau,
        "PanelID_cuoi": pid_cuoi,
        "So_luot_fit": len(panel),
        "So_du_doan": int(du_doan.size),
        "SHA256_dau_ra": bam_file([
            file_metrics,
            file_du_doan
        ])
    }

    core.save_json(file_cp, cp)

    return metrics_luu, file_cp, len(panel)


def xu_ly_fold_cap(fold, cap, ke_hoach_nb):
    bat_dau = time.perf_counter()

    thu_muc = core.ensure_dir(
        THU_MUC_RA / f"fold{fold}" / cap
    )

    dau_vao = tao_dau_vao_checkpoint(
        fold,
        cap
    )

    file_cp = thu_muc / "checkpoint.json"

    if file_cp.exists():
        cp = core.doc_json(file_cp)

        yeu_cau(
            cp["Trang_thai"] == "DA_KIEM_CHUNG"
            and cp["Dau_vao"] == dau_vao,
            "Checkpoint Fold-Cap khong tuong thich"
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_checkpoint"]
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_dau_ra"]
        )

        print(
            f"Fold {fold}/{cap}: "
            f"{cp['So_panel']} panel da hoan thanh"
        )

        return cp, file_cp

    ke_hoach, panel, offsets, cols = doc_panel(
        fold,
        cap,
        ke_hoach_nb
    )

    du_lieu = core.load_dataset(
        fold,
        cap
    )

    y_train = np.asarray(
        du_lieu["y_train"],
        dtype=np.int64
    )

    y_val = np.asarray(
        du_lieu["y_val"],
        dtype=np.int64
    )

    danh_sach_lop = [
        str(x)
        for x in du_lieu["Danh_sach_lop"]
    ]

    labels = np.arange(
        len(danh_sach_lop),
        dtype=np.int64
    )

    yeu_cau(
        np.array_equal(np.unique(y_train), labels)
        and np.array_equal(np.unique(y_val), labels)
        and len(labels) <= 256,
        "Sai nhan training hoac validation"
    )

    cv = core.load_cv()

    mau_val = cv.iloc[
        du_lieu["dong_val"]
    ].index.astype(str).to_numpy()

    yeu_cau(
        len(mau_val) == len(y_val)
        and len(np.unique(mau_val)) == len(mau_val),
        "Sai SampleID validation"
    )

    df_mau = pd.DataFrame({
        "Cot_du_doan": np.arange(len(y_val)),
        "SampleID": mau_val,
        "Nhan_that": y_val,
        "Ten_lop": np.asarray(danh_sach_lop)[y_val]
    })

    file_mau = thu_muc / "danh_sach_validation.csv"

    luu_csv(df_mau, file_mau)

    cac_metrics = []
    cac_checkpoint = []

    n_fit_moi = 0
    n_panel = len(panel)

    with threadpool_limits(limits=4):
        for dau in range(0, n_panel, BATCH_SIZE):
            cuoi = min(dau + BATCH_SIZE, n_panel)

            metrics, cp_batch, n_fit = xu_ly_batch(
                thu_muc,
                panel.iloc[dau:cuoi],
                offsets,
                cols,
                du_lieu,
                y_train,
                y_val,
                labels,
                dau_vao
            )

            cac_metrics.append(metrics)
            cac_checkpoint.append(cp_batch)

            n_fit_moi += n_fit

            if cuoi % 500 == 0 or cuoi == n_panel:
                print(
                    f"Fold {fold}/{cap}: "
                    f"{cuoi}/{n_panel} panel; "
                    f"{time.perf_counter()-bat_dau:.1f}s",
                    flush=True
                )

    metrics = pd.concat(
        cac_metrics,
        ignore_index=True
    ).sort_values("PanelID").reset_index(drop=True)

    yeu_cau(
        len(metrics) == n_panel
        and not metrics["PanelID"].duplicated().any()
        and np.array_equal(
            metrics["PanelID"].to_numpy(),
            panel["PanelID"].to_numpy()
        ),
        "Sai tong hop panel NB"
    )

    cot_metrics = [
        "PanelID",
        "Model",
        "So_mau_train",
        "So_mau_val",
        "So_lop",
        "Thoi_gian_doc_s",
        "Thoi_gian_train_s",
        "Thoi_gian_predict_s"
    ] + CAC_METRICS

    metrics_day_du = ke_hoach.merge(
        metrics[cot_metrics],
        on="PanelID",
        how="left",
        validate="many_to_one"
    )

    yeu_cau(
        len(metrics_day_du) == 3510
        and not metrics_day_du[CAC_METRICS]
        .isna().any().any()
        and not metrics_day_du.duplicated(
            KHOA_CAU_HINH
        ).any(),
        "Sai anh xa metrics ve cau hinh AIM"
    )

    file_metrics = thu_muc / "metrics_panel_duy_nhat.csv"

    file_day_du = thu_muc / "metrics_day_du.csv"

    luu_csv(metrics, file_metrics)
    luu_csv(metrics_day_du, file_day_du)

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Dau_vao": dau_vao,
        "Fold": fold,
        "Cap": cap,
        "Model": "NB",
        "So_panel": n_panel,
        "So_cau_hinh": len(metrics_day_du),
        "So_luot_fit": n_panel,
        "So_luot_fit_phien_nay": n_fit_moi,
        "So_mau_train": len(y_train),
        "So_mau_val": len(y_val),
        "Danh_sach_lop": danh_sach_lop,
        "So_du_doan": n_panel * len(y_val),
        "So_batch": len(cac_checkpoint),
        "Thoi_gian_doc_s": float(
            metrics["Thoi_gian_doc_s"].sum()
        ),
        "Thoi_gian_train_s": float(
            metrics["Thoi_gian_train_s"].sum()
        ),
        "Thoi_gian_predict_s": float(
            metrics["Thoi_gian_predict_s"].sum()
        ),
        "Thoi_gian_phien_nay_s":
            time.perf_counter() - bat_dau,
        "Da_tuning": False,
        "Da_impute": False,
        "Da_scaling": False,
        "Su_dung_test": False,
        "SHA256_checkpoint": bam_file(
            cac_checkpoint
        ),
        "SHA256_dau_ra": bam_file([
            file_mau,
            file_metrics,
            file_day_du
        ])
    }

    core.save_json(file_cp, cp)

    del du_lieu

    return cp, file_cp


def tong_hop_random(df):
    df = df.copy()

    df["FS"] = df["FS"].replace({
        "Random_42": "Random",
        "Random_123": "Random",
        "Random_2026": "Random"
    })

    khoa = [
        "Fold",
        "Cap"
    ] + KHOA_CAU_HINH

    dem = df.groupby(
        khoa,
        as_index=False
    ).size()

    yeu_cau(
        (
            dem.loc[dem["FS"] == "Random", "size"] == 3
        ).all()
        and (
            dem.loc[dem["FS"] != "Random", "size"] == 1
        ).all(),
        "Sai so seed Random"
    )

    return df.groupby(
        khoa,
        as_index=False
    )[CAC_METRICS].mean()


def tong_hop_cv(df):
    khoa = ["Cap"] + KHOA_CAU_HINH

    nhom = df.groupby(
        khoa,
        as_index=False
    )

    dem = nhom["Fold"].nunique()

    yeu_cau(
        (dem["Fold"] == 5).all(),
        "Thieu fold khi tong hop"
    )

    mean = nhom[CAC_METRICS].mean()

    std = nhom[CAC_METRICS].std(ddof=1)

    mean = mean.rename(
        columns={
            x: f"{x}_mean"
            for x in CAC_METRICS
        }
    )

    std = std.rename(
        columns={
            x: f"{x}_std"
            for x in CAC_METRICS
        }
    )

    return mean.merge(
        std,
        on=khoa,
        validate="one_to_one"
    )


def tong_hop_7_cap(df):
    nhom = df.groupby(
        KHOA_CAU_HINH,
        as_index=False
    )

    dem = nhom["Cap"].nunique()

    yeu_cau(
        (dem["Cap"] == 7).all(),
        "Thieu cap phan loai"
    )

    bang = nhom.agg(
        Macro_F1_overall=(
            "Macro_F1_mean", "mean"
        ),
        Macro_F1_min_cap=(
            "Macro_F1_mean", "min"
        ),
        Macro_F1_max_cap=(
            "Macro_F1_mean", "max"
        ),
        Macro_F1_std_cap=(
            "Macro_F1_mean", "std"
        ),
        Macro_F1_std_fold_mean=(
            "Macro_F1_std", "mean"
        )
    )

    pivot = df.pivot(
        index=KHOA_CAU_HINH,
        columns="Cap",
        values="Macro_F1_mean"
    ).reset_index()

    pivot = pivot.rename(
        columns={
            cap: f"Macro_F1_{cap}"
            for cap in core.CAPS
        }
    )

    bang = bang.merge(
        pivot,
        on=KHOA_CAU_HINH,
        validate="one_to_one"
    )

    return bang.sort_values(
        [
            "Macro_F1_overall",
            "Macro_F1_min_cap",
            "K"
        ],
        ascending=[False, False, True]
    ).reset_index(drop=True)


def tong_hop(cac_cp, cac_file_cp):
    thu_muc = core.ensure_dir(
        THU_MUC_RA / "tong_hop"
    )

    yeu_cau(
        len(cac_cp) == 35
        and sum(cp["So_panel"] for cp in cac_cp) == 67061
        and sum(cp["So_cau_hinh"] for cp in cac_cp) == 122850,
        "Sai tong so panel hoac cau hinh"
    )

    cac_bang = []

    for cp in cac_cp:
        file = (
            THU_MUC_RA
            / f"fold{cp['Fold']}"
            / str(cp["Cap"])
            / "metrics_day_du.csv"
        )

        core.kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

        cac_bang.append(doc_csv(file))

    df = pd.concat(
        cac_bang,
        ignore_index=True
    )

    yeu_cau(
        len(df) == 122850
        and not df.duplicated(
            ["Fold", "Cap"] + KHOA_CAU_HINH
        ).any(),
        "Sai metrics toan bo"
    )

    df_random = tong_hop_random(df)

    df_cv = tong_hop_cv(df_random)

    df_7_cap = tong_hop_7_cap(df_cv)

    yeu_cau(
        len(df_random) == 103950
        and len(df_cv) == 20790
        and len(df_7_cap) == 2970,
        "Sai kich thuoc bang tong hop"
    )

    tot_nhat_aim = df_7_cap.sort_values(
        "Macro_F1_overall",
        ascending=False
    ).drop_duplicates("AIM")

    tot_nhat_fs = df_7_cap.sort_values(
        "Macro_F1_overall",
        ascending=False
    ).drop_duplicates("FS")

    tot_nhat_k = df_7_cap.sort_values(
        "Macro_F1_overall",
        ascending=False
    ).drop_duplicates("K")

    tot_nhat_cap = df_cv.sort_values(
        ["Macro_F1_mean", "Macro_F1_std", "K"],
        ascending=[False, True, True]
    ).drop_duplicates("Cap")

    cot_tg = [
        "Fold",
        "Cap",
        "So_panel",
        "So_cau_hinh",
        "Thoi_gian_doc_s",
        "Thoi_gian_train_s",
        "Thoi_gian_predict_s"
    ]

    df_tg = pd.DataFrame([
        {cot: cp[cot] for cot in cot_tg}
        for cp in cac_cp
    ])

    cac_bang_ra = {
        "metrics_122850_cau_hinh.csv": df,
        "metrics_random_trung_binh.csv": df_random,
        "tong_hop_5_fold.csv": df_cv,
        "tong_hop_7_cap.csv": df_7_cap,
        "tot_nhat_theo_aim.csv": tot_nhat_aim,
        "tot_nhat_theo_fs.csv": tot_nhat_fs,
        "tot_nhat_theo_k.csv": tot_nhat_k,
        "tot_nhat_theo_cap.csv": tot_nhat_cap,
        "thoi_gian_fold_cap.csv": df_tg
    }

    cac_file = []

    for ten, bang in cac_bang_ra.items():
        file = thu_muc / ten
        luu_csv(bang, file)
        cac_file.append(file)

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Model": "NB",
        "So_to_hop_fold_cap": 35,
        "So_luot_fit": 67061,
        "So_cau_hinh": 122850,
        "So_cau_hinh_sau_random": len(df_random),
        "So_cau_hinh_cv": len(df_cv),
        "So_cau_hinh_7_cap": len(df_7_cap),
        "Thoi_gian_doc_s": float(
            df_tg["Thoi_gian_doc_s"].sum()
        ),
        "Thoi_gian_train_s": float(
            df_tg["Thoi_gian_train_s"].sum()
        ),
        "Thoi_gian_predict_s": float(
            df_tg["Thoi_gian_predict_s"].sum()
        ),
        "Random_tong_hop": "Mean 3 seeds within fold",
        "Trong_so_7_cap": "Bang nhau",
        "Da_tuning": False,
        "Su_dung_test": False,
        "Da_chon_cau_hinh_cuoi_cung": False,
        "SHA256_nguon": bam_file([FILE_CP]),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            Path(core.__file__).resolve(),
            Path(aim.__file__).resolve()
        ]),
        "SHA256_checkpoint": bam_file(cac_file_cp),
        "SHA256_dau_ra": bam_file(cac_file)
    }

    file_cp = thu_muc / "checkpoint.json"

    core.save_json(file_cp, cp)

    print("\nFold-Cap: 35/35")
    print("Luot fit NB: 67,061")
    print("Cau hinh ML: 122,850")
    print("Cau hinh tong hop 7 cap: 2,970")

    print("\nTop 10 cau hinh:")

    print(
        df_7_cap[
            KHOA_CAU_HINH + [
                "Macro_F1_overall",
                "Macro_F1_min_cap"
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nTot nhat theo AIM:")

    print(
        tot_nhat_aim[
            KHOA_CAU_HINH + [
                "Macro_F1_overall",
                "Macro_F1_min_cap"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\nThoi gian train va predict:",
        f"{(cp['Thoi_gian_train_s'] + cp['Thoi_gian_predict_s'])/3600:.4f} gio"
    )

    print(
        "SHA256 checkpoint:",
        core.sha256_file(file_cp)
    )


def doc_tham_so():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold",
        type=int,
        choices=core.FOLDS
    )

    parser.add_argument(
        "--cap",
        choices=core.CAPS
    )

    parser.add_argument(
        "--all",
        action="store_true"
    )

    args = parser.parse_args()

    if args.all:
        yeu_cau(
            args.fold is None and args.cap is None,
            "Khong ket hop --all voi --fold/--cap"
        )

        return core.FOLDS, core.CAPS, True

    yeu_cau(
        args.fold is not None
        and args.cap is not None,
        "Chi dinh --fold va --cap hoac --all"
    )

    return [args.fold], [args.cap], False


def main():
    bat_dau = time.perf_counter()

    folds, caps, toan_bo = doc_tham_so()

    ke_hoach_nb = kiem_tra_dau_vao()

    cac_cp = []
    cac_file_cp = []

    for fold, cap in product(folds, caps):
        cp, file_cp = xu_ly_fold_cap(
            fold,
            cap,
            ke_hoach_nb
        )

        cac_cp.append(cp)
        cac_file_cp.append(file_cp)

        print(
            f"Fold {fold}/{cap}: "
            f"{cp['So_panel']} fit; "
            f"{cp['So_cau_hinh']} cau hinh",
            flush=True
        )

    if toan_bo:
        tong_hop(cac_cp, cac_file_cp)

    else:
        cp = cac_cp[0]

        print(
            "Luot fit phien nay:",
            cp["So_luot_fit_phien_nay"]
        )

        print("So du doan:", cp["So_du_doan"])

        for cot in [
            "Thoi_gian_doc_s",
            "Thoi_gian_train_s",
            "Thoi_gian_predict_s"
        ]:
            print(f"{cot}: {cp[cot]:.4f}")

        print(
            "SHA256 checkpoint:",
            core.sha256_file(cac_file_cp[0])
        )

    print(
        "Tong thoi gian:",
        f"{time.perf_counter()-bat_dau:.2f}s"
    )


if __name__ == "__main__":
    main()
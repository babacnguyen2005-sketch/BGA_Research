"""
9.2d - Danh gia hieu nang Feature Selection.

1. Lua chon panel:

    P_f,c,s,k = {j: 1 <= R_f,c,s,j <= k}

- f: Fold.
- c: Cap phan loai.
- s: phuong phap Feature Selection.
- j: SNP.
- R: thu hang SNP.
- k: kich thuoc panel.
- P: tap SNP duoc lua chon.

2. Huan luyen va du doan:

    M_f,c,s,k = fit(X_train[:, P], y_train)

    y_pred = M_f,c,s,k(X_val[:, P])

- M: model KNN, NB, DT hoac XGB.
- X_train: genotype Training.
- X_val: genotype Validation.
- y_train: nhan Training.
- y_pred: nhan du doan Validation.

3. Chi so danh gia:

    Accuracy = sum(TP_c) / N

    Precision_c = TP_c / (TP_c + FP_c)

    Recall_c = TP_c / (TP_c + FN_c)

    F1_c = 2 * Precision_c * Recall_c
           / (Precision_c + Recall_c)

    Macro_F1 = sum(F1_c) / C

    Macro_Precision = sum(Precision_c) / C

    Macro_Recall = sum(Recall_c) / C

    Balanced_Accuracy = sum(Recall_c) / C

- C: so lop.
- N: so mau Validation.
- TP, FP, FN: cac thanh phan confusion matrix.
- Mau so bang 0 thi chi so tuong ung bang 0.

4. Tong hop Cross-validation:

    Mean_F1 = sum(F1_f) / 5

    SD_F1 = sqrt(sum((F1_f - Mean_F1)^2) / 4)

- SD su dung sample standard deviation, ddof=1.

5. Random Selection:

    F1_random_f = sum(F1_f,r) / 3

- r thuoc {42, 123, 2026}.
- Trung binh 3 seed trong tung fold truoc khi
  tong hop 5 fold.
- Khong chon seed tot nhat.

6. Danh gia chung 7 cap:

    F1_overall = sum(Mean_F1_c) / 7

    F1_min = min(Mean_F1_c)

- Moi cap co trong so bang nhau.
- F1_min theo doi cap co hieu nang thap nhat.

7. Tai su dung ket qua:

    H(P) = SHA256(sort(P))

- P: tap chi so SNP trong bang anh xa.
- Chuan hoa thu tu cot SNP truoc khi fit.
- Hai panel co cung tap SNP trong cung Fold-Cap
  va cung model chi can huan luyen mot lan.
- Kiem tra tap SNP thuc te khi hash trung.

8. Phuong phap:

- Kiem tra checkpoint 9.2c va SHA256.
- Kiem tra thu hang SNP va anh xa genotype.
- Su dung 13 luot xep hang cua 11 phuong phap.
- Khao sat k = 50, 100, 200, 500, 1000.
- Giu hyperparameter model nhu Phan 8.
- Gioi han 4 threads.
- Luu metrics, confusion matrix, OOF prediction.
- Luu panel va anh xa cau hinh trung lap.
- Checkpoint rieng cho tung Fold-Cap.
- Ho tro tiep tuc sau khi gian doan.

9. Gia dinh:

- Genotype ALT dosage 0/1/2.
- Khong missing, imputation hoac scaling.
- Feature Selection da fit tren Training.
- Validation chi dung de danh gia.
- Khong su dung held-out Test.
- Khong tinh lai AIM, MAC, LD hoac Feature Selection.
- Khong co dinh panel cuoi cung.
- Union sau LD khong dam bao moi cap SNP doc lap LD.
- Ket qua CV dung cho phat trien model,
  khong phai danh gia nested CV doc lap.
"""

from pathlib import Path
from itertools import product

import hashlib
import time

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

import phase9_core as core


ROOT = core.ROOT

FS_ROOT = (
    core.FS_ROOT / "diem_feature_selection"
)

THU_MUC_RA = (
    core.FS_ROOT / "danh_gia_feature_selection"
)

FILE_SCRIPT = Path(__file__).resolve()

FILE_CORE = Path(core.__file__).resolve()

FILE_FS = (
    FS_ROOT / "tong_hop/checkpoint.json"
)

SHA_FS = (
    "2f79d653b6195e2dc368f796e121cc2b51"
    "a2cb7ea29f5e80a88dfbb63ad58e75"
)

CAC_K = [50, 100, 200, 500, 1000]

CAC_MODEL = ["KNN", "NB", "DT", "XGB"]

CAC_FS = [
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

CAC_METRIC = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

THREADS = 4

SEED = 42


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


def doc_csv(file):

    return pd.read_csv(
        file,
        dtype={
            "Cap": str,
            "SampleID": str
        }
    )


def doc_checkpoint_fs():

    core.kiem_tra_sha(
        FILE_FS,
        SHA_FS
    )

    cp = core.doc_json(
        FILE_FS
    )

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["So_to_hop_fold_cap"] == 35
        and cp["So_phuong_phap"] == 11
        and cp["So_luot_xep_hang"] == 455,
        "Checkpoint FS chua day du"
    )

    yeu_cau(
        cp["Tong_luot_SNP_union"] == 4060159
        and cp["Tong_luot_MAC_khop"] == 4060159
        and cp["Tong_luot_SNP_xep_hang"]
        == 49071908,
        "Sai quy mo Feature Selection"
    )

    yeu_cau(
        cp["Su_dung_validation_tinh_diem"]
        is False
        and cp["Su_dung_test"] is False,
        "Checkpoint FS co ro ri du lieu"
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_script"]
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_dau_ra"]
    )

    yeu_cau(
        len(cp["SHA256_checkpoint"]) == 35,
        "Sai so checkpoint FS"
    )

    return cp


def doc_thu_hang(
    fold,
    cap,
    du_lieu,
    cp_fs
):

    thu_muc = (
        FS_ROOT
        / f"fold{fold}"
        / cap
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    core.kiem_tra_file(
        file_cp,
        cp_fs["SHA256_checkpoint"]
    )

    cp = core.doc_json(
        file_cp
    )

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Fold"] == fold
        and str(cp["Cap"]) == cap
        and cp["So_luot_xep_hang"] == 13,
        "Sai checkpoint FS Fold-Cap"
    )

    yeu_cau(
        cp["Su_dung_validation_tinh_diem"]
        is False
        and cp["Su_dung_test"] is False,
        "Phat hien ro ri du lieu FS"
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_nguon"]
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_script"]
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_dau_ra"]
    )

    P = du_lieu["So_SNP"]

    yeu_cau(
        cp["So_SNP_union"] == P
        and cp["So_MAC_khop"] == P,
        "Sai so SNP FS"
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

    hang = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        hang.shape == (13, P)
        and hang.dtype == np.uint32,
        "Sai ma tran thu hang FS"
    )

    snp = doc_csv(
        file_snp
    )

    pp = doc_csv(
        file_pp
    )

    yeu_cau(
        np.array_equal(
            snp["Cot_FS"].to_numpy(),
            np.arange(P)
        ),
        "Sai Cot_FS"
    )

    meta = du_lieu["metadata"]

    for cot in meta.columns:

        yeu_cau(
            np.array_equal(
                snp[cot].to_numpy(),
                meta[cot].to_numpy()
            ),
            f"Metadata FS khong khop: {cot}"
        )

    yeu_cau(
        pp["Phuong_phap"].tolist()
        == CAC_FS,
        "Sai thu tu phuong phap FS"
    )

    yeu_cau(
        np.array_equal(
            pp["Dong_mang"].to_numpy(),
            np.arange(13)
        ),
        "Sai Dong_mang FS"
    )

    for dong, ten in enumerate(
        CAC_FS
    ):

        r = hang[dong]

        if ten == "ANOVA_XGB_gain":

            so_snp = min(
                10000, P
            )

        else:

            so_snp = P

        r_duong = r[r > 0]

        yeu_cau(
            len(r_duong) == so_snp,
            f"Sai so SNP xep hang: {ten}"
        )

        yeu_cau(
            np.array_equal(
                np.sort(r_duong),
                np.arange(
                    1, so_snp + 1
                )
            ),
            f"Thu hang khong hop le: {ten}"
        )

        yeu_cau(
            so_snp >= max(CAC_K),
            f"Khong du SNP: {ten}"
        )

    return hang, file_cp


def tao_model(ten, so_lop):

    if ten == "KNN":

        return KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform",
            algorithm="brute",
            metric="euclidean",
            n_jobs=THREADS
        )

    if ten == "NB":

        return CategoricalNB(
            alpha=1.0,
            fit_prior=True,
            min_categories=3
        )

    if ten == "DT":

        return DecisionTreeClassifier(
            criterion="gini",
            splitter="best",
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=None,
            class_weight=None,
            random_state=SEED,
            ccp_alpha=0.0
        )

    if ten == "XGB":

        return XGBClassifier(
            booster="gbtree",
            objective="multi:softprob",
            num_class=so_lop,
            eval_metric="mlogloss",
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            tree_method="hist",
            max_bin=4,
            subsample=1.0,
            colsample_bytree=1.0,
            min_child_weight=1,
            gamma=0,
            reg_lambda=1,
            reg_alpha=0,
            random_state=SEED,
            n_jobs=THREADS,
            verbosity=0
        )

    raise ValueError(
        f"Model khong hop le: {ten}"
    )


def tinh_metrics(
    y,
    pred,
    so_lop
):

    labels = np.arange(
        so_lop
    )

    metrics = {
        "Accuracy": float(
            accuracy_score(y, pred)
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y, pred
            )
        ),

        "Macro_Precision": float(
            precision_score(
                y,
                pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "Macro_Recall": float(
            recall_score(
                y,
                pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "Macro_F1": float(
            f1_score(
                y,
                pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        )
    }

    yeu_cau(
        all(
            0 <= x <= 1
            for x in metrics.values()
        ),
        "Metric ngoai pham vi"
    )

    yeu_cau(
        np.isclose(
            metrics["Balanced_Accuracy"],
            metrics["Macro_Recall"]
        ),
        "Balanced Accuracy khong khop Recall"
    )

    cm = confusion_matrix(
        y,
        pred,
        labels=labels
    )

    yeu_cau(
        cm.sum() == len(y),
        "Sai confusion matrix"
    )

    return metrics, cm


def bam_panel(cot):

    cot = np.asarray(
        cot,
        dtype="<u4"
    )

    return hashlib.sha256(
        cot.tobytes()
    ).hexdigest()


def tao_ke_hoach(hang):

    cac_panel = {}

    ke_hoach = []

    for dong, pp in enumerate(
        CAC_FS
    ):

        r = hang[dong]

        for k in CAC_K:

            cot = np.flatnonzero(
                (r > 0) & (r <= k)
            ).astype(np.int64)

            yeu_cau(
                len(cot) == k,
                f"Sai kich thuoc panel: {pp}, {k}"
            )

            # Chuan hoa thu tu cot

            cot = np.sort(cot)

            sha = bam_panel(cot)

            if sha in cac_panel:

                yeu_cau(
                    np.array_equal(
                        cot,
                        cac_panel[sha]["Cot"]
                    ),
                    "Trung hash nhung khac panel"
                )

            else:

                panel_id = (
                    f"P{len(cac_panel) + 1:03d}"
                )

                cac_panel[sha] = {
                    "PanelID": panel_id,
                    "Cot": cot,
                    "K": k
                }

            ke_hoach.append({
                "Phuong_phap": pp,
                "K": k,
                "PanelID": (
                    cac_panel[sha]["PanelID"]
                ),
                "SHA256_panel": sha
            })

    yeu_cau(
        len(ke_hoach) == 65,
        "Sai so cau hinh panel FS"
    )

    return cac_panel, pd.DataFrame(
        ke_hoach
    )


def kiem_tra_checkpoint(
    file_cp,
    fold,
    cap
):

    cp = core.doc_json(
        file_cp
    )

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Fold"] == fold
        and str(cp["Cap"]) == cap
        and cp["So_cau_hinh_ML"] == 260,
        "Sai checkpoint danh gia FS"
    )

    yeu_cau(
        cp["Su_dung_test"] is False
        and cp["Tinh_lai_FS"] is False,
        "Sai trang thai danh gia FS"
    )

    core.kiem_tra_file(
        FILE_SCRIPT,
        cp["SHA256_script"]
    )

    core.kiem_tra_file(
        FILE_CORE,
        cp["SHA256_script"]
    )

    core.kiem_tra_file(
        FILE_FS,
        cp["SHA256_nguon"]
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_nguon"]
    )

    core.kiem_tra_danh_sach_sha(
        cp["SHA256_dau_ra"]
    )

    return cp


def xu_ly_fold_cap(
    fold,
    cap,
    cp_fs
):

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

    hang, file_cp_fs = doc_thu_hang(
        fold,
        cap,
        du_lieu,
        cp_fs
    )

    cac_panel, ke_hoach = (
        tao_ke_hoach(hang)
    )

    ke_hoach.insert(
        0, "Cap", cap
    )

    ke_hoach.insert(
        0, "Fold", fold
    )

    y_train = du_lieu[
        "y_train"
    ]

    y_val = du_lieu[
        "y_val"
    ]

    lop = du_lieu[
        "Danh_sach_lop"
    ]

    C = len(lop)

    N_train = len(y_train)

    N_val = len(y_val)

    cv = core.load_cv()

    sample_val = cv.index.to_numpy()[
        du_lieu["dong_val"]
    ]

    meta = du_lieu[
        "metadata"
    ]

    bang_panel = []

    bang_metrics = []

    bang_cm = []

    bang_oof = []

    for sha, panel in cac_panel.items():

        panel_id = panel["PanelID"]

        cot = panel["Cot"]

        k = panel["K"]

        X_train = (
            core.load_training_matrix(
                du_lieu,
                cot
            )
        )

        X_val = (
            core.load_validation_matrix(
                du_lieu,
                cot
            )
        )

        yeu_cau(
            X_train.shape == (N_train, k)
            and X_val.shape == (N_val, k),
            "Sai shape genotype panel"
        )

        for j, idx in enumerate(cot):

            bang_panel.append({
                "Fold": fold,
                "Cap": cap,
                "PanelID": panel_id,
                "K": k,
                "Cot_model": j,
                "Cot_FS": int(idx),
                "VariantID": (
                    meta.iloc[idx]["VariantID"]
                ),
                "SHA256_panel": sha
            })

        for ten_model in CAC_MODEL:

            model = tao_model(
                ten_model,
                C
            )

            with threadpool_limits(
                limits=THREADS
            ):

                t0 = time.perf_counter()

                model.fit(
                    X_train,
                    y_train
                )

                t_fit = (
                    time.perf_counter() - t0
                )

                t0 = time.perf_counter()

                pred = model.predict(
                    X_val
                )

                t_pred = (
                    time.perf_counter() - t0
                )

            pred = np.asarray(
                pred,
                dtype=np.int64
            )

            yeu_cau(
                pred.shape == y_val.shape
                and (
                    (pred >= 0)
                    & (pred < C)
                ).all(),
                "Nhan du doan khong hop le"
            )

            metrics, cm = tinh_metrics(
                y_val,
                pred,
                C
            )

            bang_metrics.append({
                "Fold": fold,
                "Cap": cap,
                "PanelID": panel_id,
                "K": k,
                "Model": ten_model,
                "So_mau_train": N_train,
                "So_mau_val": N_val,
                "So_lop": C,
                **metrics,
                "Thoi_gian_train_s": t_fit,
                "Thoi_gian_predict_s": t_pred
            })

            for i in range(C):

                for j in range(C):

                    bang_cm.append({
                        "Fold": fold,
                        "Cap": cap,
                        "PanelID": panel_id,
                        "Model": ten_model,
                        "Nhan_that": lop[i],
                        "Nhan_du_doan": lop[j],
                        "So_mau": int(cm[i, j])
                    })

            for i in range(N_val):

                bang_oof.append({
                    "Fold": fold,
                    "Cap": cap,
                    "PanelID": panel_id,
                    "Model": ten_model,
                    "SampleID": sample_val[i],
                    "Nhan_that": lop[y_val[i]],
                    "Nhan_du_doan": lop[pred[i]]
                })

            del model, pred

        del X_train, X_val

    df_panel = pd.DataFrame(
        bang_panel
    )

    df_metrics = pd.DataFrame(
        bang_metrics
    )

    df_cm = pd.DataFrame(
        bang_cm
    )

    df_oof = pd.DataFrame(
        bang_oof
    )

    so_panel = len(
        cac_panel
    )

    so_fit = so_panel * 4

    yeu_cau(
        len(df_metrics) == so_fit,
        "Sai so luot fit ML"
    )

    yeu_cau(
        len(df_cm) == so_fit * C * C,
        "Sai so dong confusion matrix"
    )

    yeu_cau(
        len(df_oof) == so_fit * N_val,
        "Sai so dong OOF"
    )

    yeu_cau(
        not df_oof.duplicated([
            "PanelID",
            "Model",
            "SampleID"
        ]).any(),
        "Trung du doan OOF"
    )

    # Mo rong ket qua theo cau hinh FS

    df_day_du = ke_hoach.merge(
        df_metrics,
        on=[
            "Fold",
            "Cap",
            "PanelID",
            "K"
        ],
        how="left",
        validate="many_to_many"
    )

    yeu_cau(
        len(df_day_du) == 260,
        "Sai so cau hinh danh gia"
    )

    yeu_cau(
        not df_day_du.duplicated([
            "Phuong_phap",
            "K",
            "Model"
        ]).any(),
        "Trung cau hinh danh gia"
    )

    yeu_cau(
        not df_day_du[
            CAC_METRIC
        ].isna().any().any(),
        "Thieu metric"
    )

    cac_bang = {
        "ke_hoach_panel.csv": ke_hoach,
        "danh_sach_snp_panel.csv": df_panel,
        "metrics_panel_duy_nhat.csv": df_metrics,
        "metrics_day_du.csv": df_day_du,
        "confusion_matrix.csv": df_cm,
        "du_doan_validation.csv": df_oof
    }

    cac_file = []

    for ten, df in cac_bang.items():

        file = thu_muc / ten

        luu_csv(
            df,
            file
        )

        df_luu = doc_csv(
            file
        )

        yeu_cau(
            df_luu.shape == df.shape
            and df_luu.columns.tolist()
            == df.columns.tolist(),
            f"Sai bang da luu: {ten}"
        )

        cac_file.append(
            file
        )

    # Kiem tra lai metrics tu OOF da luu

    oof_luu = doc_csv(
        thu_muc
        / "du_doan_validation.csv"
    )

    metrics_luu = doc_csv(
        thu_muc
        / "metrics_panel_duy_nhat.csv"
    )

    cm_luu = doc_csv(
        thu_muc
        / "confusion_matrix.csv"
    )

    ma_lop = {
        ten: i
        for i, ten in enumerate(lop)
    }

    for row in metrics_luu.itertuples(
        index=False
    ):

        mask = (
            (
                oof_luu["PanelID"]
                == row.PanelID
            )
            & (
                oof_luu["Model"]
                == row.Model
            )
        )

        oof = oof_luu.loc[
            mask
        ]

        yeu_cau(
            oof["SampleID"].tolist()
            == sample_val.tolist(),
            "Sai thu tu SampleID OOF"
        )

        y = oof["Nhan_that"].map(
            ma_lop
        ).to_numpy()

        pred = oof["Nhan_du_doan"].map(
            ma_lop
        ).to_numpy()

        yeu_cau(
            np.array_equal(y, y_val),
            "Sai nhan Validation OOF"
        )

        metrics, cm = tinh_metrics(
            y,
            pred,
            C
        )

        for ten in CAC_METRIC:

            yeu_cau(
                np.isclose(
                    metrics[ten],
                    getattr(row, ten),
                    rtol=0,
                    atol=1e-12
                ),
                f"Metric OOF khong khop: {ten}"
            )

        mask_cm = (
            (
                cm_luu["PanelID"]
                == row.PanelID
            )
            & (
                cm_luu["Model"]
                == row.Model
            )
        )

        cm_cu = cm_luu.loc[
            mask_cm
        ].pivot(
            index="Nhan_that",
            columns="Nhan_du_doan",
            values="So_mau"
        ).reindex(
            index=lop,
            columns=lop
        ).to_numpy()

        yeu_cau(
            np.array_equal(
                cm, cm_cu
            ),
            "Confusion matrix khong khop OOF"
        )

    cp_con_fs = core.doc_json(
        file_cp_fs
    )

    sha_nguon = dict(
        cp_con_fs["SHA256_nguon"]
    )

    sha_nguon.update(
        cp_con_fs["SHA256_dau_ra"]
    )

    sha_nguon.update({
        core.ten_file(FILE_FS):
            SHA_FS,

        core.ten_file(file_cp_fs):
            cp_fs["SHA256_checkpoint"][
                core.ten_file(file_cp_fs)
            ]
    })

    thoi_gian = (
        time.perf_counter()
        - bat_dau
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2d",
        "Fold": fold,
        "Cap": cap,
        "So_mau_train": N_train,
        "So_mau_val": N_val,
        "So_lop": C,
        "Danh_sach_lop": lop,
        "So_phuong_phap_FS": 11,
        "So_luot_FS": 13,
        "Khao_sat_K": CAC_K,
        "Danh_sach_model": CAC_MODEL,
        "So_panel_ly_thuyet": 65,
        "So_panel_duy_nhat": so_panel,
        "So_cau_hinh_ML": 260,
        "So_luot_fit_thuc_te": so_fit,
        "So_luot_fit_tai_su_dung": (
            260 - so_fit
        ),
        "So_du_doan_OOF": len(df_oof),
        "So_metrics_kiem_tra_lai": so_fit,
        "Chuan_hoa_thu_tu_cot": True,
        "Tinh_lai_FS": False,
        "Da_tuning": False,
        "Da_impute": False,
        "Da_scaling": False,
        "Su_dung_test": False,
        "Thoi_gian_train_s": float(
            df_metrics[
                "Thoi_gian_train_s"
            ].sum()
        ),
        "Thoi_gian_predict_s": float(
            df_metrics[
                "Thoi_gian_predict_s"
            ].sum()
        ),
        "Thoi_gian_s": thoi_gian,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file(
            cac_file
        )
    }

    core.save_json(
        file_cp,
        cp
    )

    print(
        f"Fold {fold} - {cap}: "
        f"260/260 cau hinh, "
        f"{so_panel}/65 panel duy nhat, "
        f"{so_fit} fit, "
        f"{260 - so_fit} tai su dung, "
        f"{thoi_gian / 60:.2f} phut",
        flush=True
    )

    return cp


def tong_hop_random(df):

    df_khac = df.loc[
        ~df["Phuong_phap"].str.startswith(
            "Random_"
        )
    ].copy()

    df_random = df.loc[
        df["Phuong_phap"].str.startswith(
            "Random_"
        )
    ].copy()

    khoa = [
        "Fold",
        "Cap",
        "Model",
        "K"
    ]

    so_seed = df_random.groupby(
        khoa
    )["Phuong_phap"].nunique()

    yeu_cau(
        (so_seed == 3).all(),
        "Thieu Random seed"
    )

    cac_cot = (
        CAC_METRIC
        + [
            "Thoi_gian_train_s",
            "Thoi_gian_predict_s"
        ]
    )

    df_random_tb = (
        df_random.groupby(
            khoa,
            as_index=False
        )[cac_cot].mean()
    )

    df_random_tb[
        "Phuong_phap"
    ] = "Random"

    df = pd.concat([
        df_khac[
            khoa
            + ["Phuong_phap"]
            + cac_cot
        ],

        df_random_tb[
            khoa
            + ["Phuong_phap"]
            + cac_cot
        ]
    ], ignore_index=True)

    yeu_cau(
        len(df) == 7700,
        "Sai so cau hinh sau tong hop Random"
    )

    return df


def tong_hop_5_fold(df):

    khoa = [
        "Cap",
        "Model",
        "Phuong_phap",
        "K"
    ]

    cac_bang = []

    for key, g in df.groupby(
        khoa,
        sort=False
    ):

        yeu_cau(
            len(g) == 5
            and set(g["Fold"])
            == set(core.FOLDS),
            "Thieu ket qua 5 fold"
        )

        row = dict(
            zip(khoa, key)
        )

        row["So_fold"] = 5

        for ten in CAC_METRIC:

            row[f"{ten}_mean"] = float(
                g[ten].mean()
            )

            row[f"{ten}_std"] = float(
                g[ten].std(ddof=1)
            )

        row["Macro_F1_min"] = float(
            g["Macro_F1"].min()
        )

        row["Macro_F1_max"] = float(
            g["Macro_F1"].max()
        )

        row["Thoi_gian_train_mean_s"] = float(
            g["Thoi_gian_train_s"].mean()
        )

        row["Thoi_gian_predict_mean_s"] = float(
            g["Thoi_gian_predict_s"].mean()
        )

        cac_bang.append(row)

    return pd.DataFrame(
        cac_bang
    )


def tong_hop_7_cap(df):

    khoa = [
        "Model",
        "Phuong_phap",
        "K"
    ]

    cac_bang = []

    for key, g in df.groupby(
        khoa,
        sort=False
    ):

        yeu_cau(
            len(g) == 7
            and set(g["Cap"])
            == set(core.CAPS),
            "Thieu ket qua 7 cap"
        )

        row = dict(
            zip(khoa, key)
        )

        row["So_cap"] = 7

        row["Macro_F1_overall"] = float(
            g["Macro_F1_mean"].mean()
        )

        row["Macro_F1_min_cap"] = float(
            g["Macro_F1_mean"].min()
        )

        row["Macro_F1_max_cap"] = float(
            g["Macro_F1_mean"].max()
        )

        row["Macro_F1_std_cap"] = float(
            g["Macro_F1_mean"].std(
                ddof=1
            )
        )

        row["Thoi_gian_train_mean_s"] = float(
            g["Thoi_gian_train_mean_s"].mean()
        )

        row["Thoi_gian_predict_mean_s"] = float(
            g["Thoi_gian_predict_mean_s"].mean()
        )

        for cap in core.CAPS:

            row[f"Macro_F1_{cap}"] = float(
                g.loc[
                    g["Cap"] == cap,
                    "Macro_F1_mean"
                ].iloc[0]
            )

        cac_bang.append(row)

    return pd.DataFrame(
        cac_bang
    ).sort_values(
        [
            "Macro_F1_overall",
            "Macro_F1_min_cap",
            "K",
            "Model",
            "Phuong_phap"
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True
        ]
    ).reset_index(drop=True)


def tong_hop_ket_qua():

    cac_cp = []

    cac_bang = []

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
            thu_muc
            / "checkpoint.json"
        )

        if not file_cp.exists():

            continue

        cp = kiem_tra_checkpoint(
            file_cp,
            fold,
            cap
        )

        df = doc_csv(
            thu_muc
            / "metrics_day_du.csv"
        )

        yeu_cau(
            len(df) == 260
            and (df["Fold"] == fold).all()
            and (df["Cap"] == cap).all(),
            "Sai bang metrics Fold-Cap"
        )

        cac_cp.append(cp)

        cac_bang.append(df)

        sha_checkpoint[
            core.ten_file(file_cp)
        ] = core.sha256_file(
            file_cp
        )

    print(
        f"\nDanh gia FS: "
        f"{len(cac_cp)}/35 Fold-Cap"
    )

    if len(cac_cp) != 35:

        return

    df = pd.concat(
        cac_bang,
        ignore_index=True
    )

    yeu_cau(
        len(df) == 9100,
        "Sai tong so cau hinh ML"
    )

    yeu_cau(
        not df.duplicated([
            "Fold",
            "Cap",
            "Model",
            "Phuong_phap",
            "K"
        ]).any(),
        "Trung cau hinh ML"
    )

    df_5fold_seed = tong_hop_5_fold(
        df
    )

    yeu_cau(
        len(df_5fold_seed) == 1820,
        "Sai tong hop 5 fold theo seed"
    )

    df_random_tb = tong_hop_random(
        df
    )

    df_5fold = tong_hop_5_fold(
        df_random_tb
    )

    yeu_cau(
        len(df_5fold) == 1540,
        "Sai tong hop 11 phuong phap"
    )

    df_7cap = tong_hop_7_cap(
        df_5fold
    )

    yeu_cau(
        len(df_7cap) == 220,
        "Sai tong hop 7 cap"
    )

    # Moi FS chon cau hinh tham khao tot nhat
    # Chi dung de mo ta ket qua phat trien

    df_best_fs = (
        df_7cap
        .drop_duplicates(
            subset=["Phuong_phap"]
        )
        .reset_index(drop=True)
    )

    yeu_cau(
        len(df_best_fs) == 11,
        "Sai tong hop Feature Selection"
    )

    # So sanh FS tai cung model va kich thuoc

    df_best_model_k = (
        df_7cap
        .drop_duplicates(
            subset=["Model", "K"]
        )
        .reset_index(drop=True)
    )

    yeu_cau(
        len(df_best_model_k) == 20,
        "Sai tong hop Model-K"
    )

    # Do nhay theo random seed

    df_random_seed = df_5fold_seed.loc[
        df_5fold_seed[
            "Phuong_phap"
        ].str.startswith("Random_")
    ].copy()

    yeu_cau(
        len(df_random_seed) == 420,
        "Sai so cau hinh Random"
    )

    df_random_sensitivity = (
        df_random_seed.groupby(
            ["Cap", "Model", "K"],
            as_index=False
        ).agg(
            So_seed=(
                "Phuong_phap", "size"
            ),
            Macro_F1_mean_seed=(
                "Macro_F1_mean", "mean"
            ),
            Macro_F1_std_seed=(
                "Macro_F1_mean", "std"
            ),
            Macro_F1_min_seed=(
                "Macro_F1_mean", "min"
            ),
            Macro_F1_max_seed=(
                "Macro_F1_mean", "max"
            )
        )
    )

    yeu_cau(
        len(df_random_sensitivity) == 140
        and (
            df_random_sensitivity[
                "So_seed"
            ] == 3
        ).all(),
        "Sai tong hop do nhay Random"
    )

    df_thoi_gian = pd.DataFrame([
        {
            "Fold": cp["Fold"],
            "Cap": cp["Cap"],
            "So_panel_duy_nhat": (
                cp["So_panel_duy_nhat"]
            ),
            "So_cau_hinh_ML": (
                cp["So_cau_hinh_ML"]
            ),
            "So_luot_fit_thuc_te": (
                cp["So_luot_fit_thuc_te"]
            ),
            "So_luot_fit_tai_su_dung": (
                cp["So_luot_fit_tai_su_dung"]
            ),
            "Thoi_gian_train_s": (
                cp["Thoi_gian_train_s"]
            ),
            "Thoi_gian_predict_s": (
                cp["Thoi_gian_predict_s"]
            ),
            "Thoi_gian_s": (
                cp["Thoi_gian_s"]
            )
        }
        for cp in cac_cp
    ])

    tong_fit = sum(
        cp["So_luot_fit_thuc_te"]
        for cp in cac_cp
    )

    tong_tai_su_dung = sum(
        cp["So_luot_fit_tai_su_dung"]
        for cp in cac_cp
    )

    yeu_cau(
        tong_fit + tong_tai_su_dung
        == 9100,
        "Sai tong so luot fit"
    )

    tong_thoi_gian = sum(
        cp["Thoi_gian_s"]
        for cp in cac_cp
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
            cp["SHA256_script"]
        )

        core.kiem_tra_danh_sach_sha(
            cp["SHA256_dau_ra"]
        )

        print(
            "Checkpoint tong hop: OK"
        )

        return

    cac_bang_ra = {
        "metrics_9100_cau_hinh.csv":
            df,

        "tong_hop_5_fold_13_FS.csv":
            df_5fold_seed,

        "metrics_random_trung_binh.csv":
            df_random_tb,

        "tong_hop_5_fold_11_FS.csv":
            df_5fold,

        "tong_hop_7_cap.csv":
            df_7cap,

        "cau_hinh_tot_nhat_theo_FS.csv":
            df_best_fs,

        "FS_tot_nhat_theo_model_k.csv":
            df_best_model_k,

        "do_nhay_random_seed.csv":
            df_random_sensitivity,

        "thoi_gian_theo_fold_cap.csv":
            df_thoi_gian
    }

    cac_file = []

    for ten, bang in cac_bang_ra.items():

        file = thu_muc / ten

        luu_csv(
            bang,
            file
        )

        yeu_cau(
            doc_csv(file).shape
            == bang.shape,
            f"Sai bang tong hop: {ten}"
        )

        cac_file.append(file)

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2d",
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_fold_cap": 35,
        "So_phuong_phap_FS": 11,
        "So_luot_FS": 13,
        "So_model": 4,
        "Khao_sat_K": CAC_K,
        "So_cau_hinh_ML": 9100,
        "So_luot_fit_thuc_te": tong_fit,
        "So_luot_fit_tai_su_dung": (
            tong_tai_su_dung
        ),
        "So_cau_hinh_5_fold_13_FS": 1820,
        "So_cau_hinh_5_fold_11_FS": 1540,
        "So_cau_hinh_tong_hop_7_cap": 220,
        "Random_tong_hop": (
            "Mean 3 seeds within fold"
        ),
        "Trong_so_7_cap": "Bang nhau",
        "Tinh_lai_FS": False,
        "Da_tuning": False,
        "Su_dung_test": False,
        "Da_chon_FS_cuoi_cung": False,
        "Da_chon_model_cuoi_cung": False,
        "Co_dinh_kich_thuoc_panel": False,
        "Tong_thoi_gian_train_s": float(
            df_thoi_gian[
                "Thoi_gian_train_s"
            ].sum()
        ),
        "Tong_thoi_gian_predict_s": float(
            df_thoi_gian[
                "Thoi_gian_predict_s"
            ].sum()
        ),
        "Tong_thoi_gian_s": (
            tong_thoi_gian
        ),
        "SHA256_nguon": {
            core.ten_file(FILE_FS):
                SHA_FS
        },
        "SHA256_checkpoint": (
            sha_checkpoint
        ),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file(
            cac_file
        )
    }

    core.save_json(
        file_cp,
        cp
    )

    print(
        df_best_fs[[
            "Phuong_phap",
            "Model",
            "K",
            "Macro_F1_overall",
            "Macro_F1_min_cap"
        ]].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.6f}"
            )
        )
    )

    print(
        "\nCau hinh ML: 9100/9100"
    )

    print(
        f"Luot fit thuc te: {tong_fit:,}"
    )

    print(
        f"Luot fit tai su dung: "
        f"{tong_tai_su_dung:,}"
    )

    print(
        "Tong hop 5 fold - 13 FS: 1820"
    )

    print(
        "Tong hop 5 fold - 11 FS: 1540"
    )

    print(
        "Tong hop 7 cap: 220"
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

    cp_fs = doc_checkpoint_fs()

    for fold, cap in ke_hoach:

        xu_ly_fold_cap(
            fold,
            cap,
            cp_fs
        )

    tong_hop_ket_qua()


if __name__ == "__main__":
    main()
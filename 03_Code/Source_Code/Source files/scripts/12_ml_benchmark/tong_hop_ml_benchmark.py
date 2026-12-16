"""
Tong hop ket qua ML Benchmark cua KNN, NB, DT va XGBoost.

1. So luot huan luyen:
   N = M * C * P * F
     = 4 * 7 * 6 * 5 = 840

   M: so mo hinh ML.
   C: so cap phan loai.
   P: so loai panel SNP.
   F: so fold.

2. So to hop danh gia:
   N_to_hop = M * C * P = 168

3. Trung binh metric qua 5 fold:
   x_mean = (1/F) * sum(x_i)

4. Do lech chuan mau:
   x_std = sqrt(sum((x_i - x_mean)^2)/(F - 1))

5. OOF (Out-of-Fold):
   Moi ca the duoc du doan dung mot lan trong moi
   to hop Model - Cap - Panel ma ca the thuoc ve.

   N_OOF = 4 * 6 * (2561 + 2561 + 2561)
         = 184392

Phuong phap:
- Doc ket qua da tong hop cua tung mo hinh.
- Kiem tra checkpoint va SHA256 cua cac file dau ra.
- Kiem tra so luong va tinh duy nhat cua cac to hop.
- Doi chieu mean va std voi ket qua tung fold.
- Gop metrics, du doan OOF va confusion matrix.

Gia dinh:
- Cac mo hinh su dung cung thiet ke chia fold.
- Cac panel AIM duoc xay dung rieng theo fold.
- Macro F1 la metric chinh.
- Khong huan luyen lai, khong tuning.
- Khong doc genotype Test.
"""

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

thu_muc_ml = goc / "data/processed/ml_benchmark"
thu_muc_tong_hop = thu_muc_ml / "tong_hop"
dau_ra = thu_muc_tong_hop / "tat_ca_model"

cac_model = ["KNN", "NB", "DT", "XGB"]

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

cac_panel = [
    "Gabara5", "Kidd55", "Seldin128",
    "GST", "In", "MI"
]

cac_metric = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

cac_file = [
    "metrics_theo_fold.csv",
    "tong_hop_5_fold.csv",
    "du_doan_OOF.csv",
    "confusion_matrix_OOF.csv"
]


def tinh_sha256(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def doc_csv(file):
    return pd.read_csv(
        file,
        dtype={
            "Model": str,
            "Cap": str,
            "Panel": str,
            "SampleID": str
        }
    )


def kiem_tra(dieu_kien, thong_bao):
    if not dieu_kien:
        raise ValueError(thong_bao)


def kiem_tra_checkpoint(model):
    thu_muc = thu_muc_tong_hop / model
    file_cp = thu_muc / "checkpoint.json"

    with open(file_cp, encoding="utf-8") as f:
        cp = json.load(f)

    kiem_tra(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        f"{model}: checkpoint khong hop le"
    )

    kiem_tra(
        cp["Model"] == model,
        f"{model}: sai ten model"
    )

    kiem_tra(
        cp["So_luot_huan_luyen"] == 210,
        f"{model}: sai so luot huan luyen"
    )

    kiem_tra(
        cp["So_to_hop_tong_hop"] == 42,
        f"{model}: sai so to hop"
    )

    kiem_tra(
        cp["So_luot_du_doan_OOF"] == 46098,
        f"{model}: sai so luot OOF"
    )

    kiem_tra(
        cp["Su_dung_test"] is False,
        f"{model}: da su dung Test"
    )

    kiem_tra(
        cp["Da_tuning"] is False,
        f"{model}: da tuning"
    )

    so_checkpoint = len(
        list((thu_muc_ml / model).rglob("checkpoint.json"))
    )

    kiem_tra(
        so_checkpoint == 210,
        f"{model}: thieu checkpoint huan luyen"
    )

    # Doi chieu SHA256 cua cac file tong hop
    for ten_file in cac_file:
        file = thu_muc / ten_file

        cac_ma_bam = [
            ma_bam
            for duong_dan, ma_bam
            in cp["SHA256_dau_ra"].items()
            if Path(duong_dan).name == ten_file
        ]

        kiem_tra(
            len(cac_ma_bam) == 1,
            f"{model}: thieu SHA256 cua {ten_file}"
        )

        kiem_tra(
            tinh_sha256(file) == cac_ma_bam[0],
            f"{model}: sai SHA256 cua {ten_file}"
        )

    return file_cp


def kiem_tra_to_hop(df, co_fold=False):
    cot = ["Cap", "Panel"]

    if co_fold:
        cot.append("Fold")

    kiem_tra(
        not df.duplicated(cot).any(),
        "Trung to hop"
    )

    if co_fold:
        mong_doi = {
            (cap, panel, fold)
            for cap in cac_cap
            for panel in cac_panel
            for fold in range(1, 6)
        }
    else:
        mong_doi = {
            (cap, panel)
            for cap in cac_cap
            for panel in cac_panel
        }

    thuc_te = set(
        df[cot].itertuples(index=False, name=None)
    )

    kiem_tra(
        thuc_te == mong_doi,
        "Thieu hoac thua to hop"
    )


def kiem_tra_metrics(df_fold, df_tong_hop):
    for _, dong in df_tong_hop.iterrows():
        nhom = df_fold[
            (df_fold["Cap"] == dong["Cap"])
            & (df_fold["Panel"] == dong["Panel"])
        ]

        kiem_tra(
            len(nhom) == 5,
            "So fold khong bang 5"
        )

        kiem_tra(
            dong["So_fold"] == 5,
            "Sai So_fold"
        )

        for metric in cac_metric:
            gia_tri = nhom[metric].to_numpy()

            kiem_tra(
                np.isfinite(gia_tri).all()
                and ((gia_tri >= 0) & (gia_tri <= 1)).all(),
                f"Metric khong hop le: {metric}"
            )

            kiem_tra(
                np.isclose(
                    gia_tri.mean(),
                    dong[f"{metric}_mean"],
                    atol=1e-6,
                    rtol=0
                ),
                f"Sai mean: {metric}"
            )

            kiem_tra(
                np.isclose(
                    gia_tri.std(ddof=1),
                    dong[f"{metric}_std"],
                    atol=1e-6,
                    rtol=0
                ),
                f"Sai std: {metric}"
            )


def main():
    file_cp_cuoi = dau_ra / "checkpoint.json"

    kiem_tra(
        not file_cp_cuoi.exists(),
        "Da co checkpoint tong hop"
    )

    cv = doc_csv(
        goc / "data/processed/splits/cv_folds.csv"
    )

    kiem_tra(
        len(cv) == 2561
        and cv["SampleID"].is_unique,
        "Sai danh sach mau CV"
    )

    cv = cv.set_index("SampleID")

    ds_fold = []
    ds_tong_hop = []
    ds_oof = []
    ds_cm = []

    sha256_nguon = {}

    for model in cac_model:
        file_cp = kiem_tra_checkpoint(model)

        thu_muc = thu_muc_tong_hop / model

        df_fold = doc_csv(
            thu_muc / "metrics_theo_fold.csv"
        )

        df_tong_hop = doc_csv(
            thu_muc / "tong_hop_5_fold.csv"
        )

        df_oof = doc_csv(
            thu_muc / "du_doan_OOF.csv"
        )

        df_cm = doc_csv(
            thu_muc / "confusion_matrix_OOF.csv"
        )

        kiem_tra(
            len(df_fold) == 210,
            f"{model}: sai so dong metrics"
        )

        kiem_tra(
            len(df_tong_hop) == 42,
            f"{model}: sai so dong tong hop"
        )

        kiem_tra(
            len(df_oof) == 46098,
            f"{model}: sai so dong OOF"
        )

        for df in [
            df_fold, df_tong_hop, df_oof, df_cm
        ]:
            if "Model" in df.columns:
                kiem_tra(
                    df["Model"].eq(model).all(),
                    f"{model}: sai nhan model"
                )
            else:
                df.insert(0, "Model", model)

        kiem_tra_to_hop(df_fold, co_fold=True)
        kiem_tra_to_hop(df_tong_hop)

        kiem_tra_metrics(df_fold, df_tong_hop)

        kiem_tra(
            not df_oof.duplicated(
                ["Cap", "Panel", "SampleID"]
            ).any(),
            f"{model}: trung mau OOF"
        )

        # Kiem tra mau, fold va nhan that cua OOF
        for cap in cac_cap:
            if cap in ["5", "26"]:
                cv_cap = cv
            else:
                cv_cap = cv[
                    cv["Superpopulation"] == cap
                ]

            cot_nhan = (
                "Superpopulation"
                if cap == "5"
                else "Population"
            )

            for panel in cac_panel:
                nhom = df_oof[
                    (df_oof["Cap"] == cap)
                    & (df_oof["Panel"] == panel)
                ].set_index("SampleID")

                kiem_tra(
                    set(nhom.index) == set(cv_cap.index),
                    f"{model} {cap} {panel}: sai mau OOF"
                )

                nhom = nhom.loc[cv_cap.index]

                kiem_tra(
                    np.array_equal(
                        nhom["Fold"].to_numpy(),
                        cv_cap["CV_Fold"].to_numpy()
                    ),
                    f"{model} {cap} {panel}: sai fold"
                )

                kiem_tra(
                    np.array_equal(
                        nhom["Nhan_that"].to_numpy(),
                        cv_cap[cot_nhan].to_numpy()
                    ),
                    f"{model} {cap} {panel}: sai nhan that"
                )

        kiem_tra(
            df_cm["So_ca_the"].sum() == len(df_oof),
            f"{model}: sai tong confusion matrix"
        )

        ds_fold.append(df_fold)
        ds_tong_hop.append(df_tong_hop)
        ds_oof.append(df_oof)
        ds_cm.append(df_cm)

        for file in [
            file_cp,
            *[thu_muc / ten for ten in cac_file]
        ]:
            sha256_nguon[
                file.relative_to(goc).as_posix()
            ] = tinh_sha256(file)

        print(
            f"{model}: 210 luot, 42 to hop, "
            f"46098 OOF - OK"
        )

    df_fold = pd.concat(ds_fold, ignore_index=True)

    df_tong_hop = pd.concat(
        ds_tong_hop, ignore_index=True
    )

    df_oof = pd.concat(ds_oof, ignore_index=True)
    df_cm = pd.concat(ds_cm, ignore_index=True)

    kiem_tra(len(df_fold) == 840, "Sai tong luot")
    kiem_tra(len(df_tong_hop) == 168, "Sai tong to hop")
    kiem_tra(len(df_oof) == 184392, "Sai tong OOF")

    dau_ra.mkdir(parents=True, exist_ok=True)

    cac_bang = {
        "metrics_theo_fold.csv": df_fold,
        "tong_hop_5_fold.csv": df_tong_hop,
        "du_doan_OOF.csv": df_oof,
        "confusion_matrix_OOF.csv": df_cm
    }

    sha256_dau_ra = {}

    for ten_file, df in cac_bang.items():
        file = dau_ra / ten_file
        file_tmp = file.with_name(file.name + ".tmp")

        df.to_csv(file_tmp, index=False)
        file_tmp.replace(file)

        sha256_dau_ra[
            file.relative_to(goc).as_posix()
        ] = tinh_sha256(file)

    file_cv = (
        goc / "data/processed/splits/cv_folds.csv"
    )

    sha256_nguon[
        file_cv.relative_to(goc).as_posix()
    ] = tinh_sha256(file_cv)

    checkpoint = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "So_model": 4,
        "So_cap": 7,
        "So_panel": 6,
        "So_fold": 5,
        "So_luot_huan_luyen": len(df_fold),
        "So_to_hop_tong_hop": len(df_tong_hop),
        "So_luot_du_doan_OOF": len(df_oof),
        "Metric_chinh": "Macro_F1_mean",
        "Da_tuning": False,
        "Su_dung_test": False,
        "SHA256_nguon": sha256_nguon,
        "SHA256_script": tinh_sha256(Path(__file__)),
        "SHA256_dau_ra": sha256_dau_ra
    }

    file_tmp = file_cp_cuoi.with_name(
        file_cp_cuoi.name + ".tmp"
    )

    with open(file_tmp, "w", encoding="utf-8") as f:
        json.dump(
            checkpoint,
            f,
            indent=4,
            ensure_ascii=False
        )

    file_tmp.replace(file_cp_cuoi)

    print(f"\nTong luot huan luyen: {len(df_fold)}")
    print(f"Tong to hop: {len(df_tong_hop)}")
    print(f"Tong luot OOF: {len(df_oof)}")


if __name__ == "__main__":
    main()
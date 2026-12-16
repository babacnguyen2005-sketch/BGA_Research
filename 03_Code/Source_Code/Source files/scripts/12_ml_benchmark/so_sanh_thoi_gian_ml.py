"""
So sanh chi phi tinh toan cua cac mo hinh ML.

1. Thoi gian trung binh qua 5 fold:

   T_mean = sum(T_i) / F

2. Do lech chuan mau:

   T_std = sqrt(sum((T_i - T_mean)^2) / (F - 1))

3. Tong thoi gian huan luyen:

   T_total = sum(T_i)

4. Thoi gian du doan trung binh moi ca the:

   T_sample_ms = 1000 * sum(T_predict_i)
                 / sum(N_validation_i)

5. Ty le thoi gian AIM va panel tham chieu:

   R_train = T_train_AIM / T_train_Ref
   R_predict = T_predict_AIM / T_predict_Ref

6. Ty trong thoi gian cua moi model:

   P_model = 100 * T_model / sum(T_all_model)

Trong do:
- F: so fold, F = 5.
- T_i: thoi gian cua fold i, tinh bang giay.
- N_validation_i: so ca the validation cua fold i.
- R: ty le thoi gian, khong co don vi.
- P_model: ty trong thoi gian, tinh bang phan tram.

Phuong phap:
- Doc metrics cua 840 luot huan luyen da kiem chung.
- Tong hop thoi gian theo Model, Cap va Panel.
- So sanh chi phi tinh toan giua AIM va panel tham chieu.
- Khong huan luyen lai mo hinh.

Gia dinh:
- Cac luot chay su dung cung may tinh va 4 luong CPU.
- Thoi gian duoc lay tu metrics da ghi nhan.
- Khong bao gom toan bo thoi gian doc du lieu,
  kiem tra SHA256 va chuan bi genotype.
- Ket qua timing co the bi anh huong boi tai he thong.
- Khong su dung Test.
"""

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

thu_muc = (
    goc / "data/processed/ml_benchmark"
    / "tong_hop/tat_ca_model"
)

dau_ra = thu_muc / "so_sanh_thoi_gian"

cac_model = ["KNN", "NB", "DT", "XGB"]

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

cac_panel_ref = [
    "Gabara5", "Kidd55", "Seldin128"
]

cac_panel_aim = ["GST", "In", "MI"]

cac_panel = cac_panel_ref + cac_panel_aim


def tinh_sha256(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


file_cp = thu_muc / "checkpoint.json"
file_nguon = thu_muc / "metrics_theo_fold.csv"

with open(file_cp, encoding="utf-8") as f:
    cp = json.load(f)

if cp["Trang_thai"] != "DA_KIEM_CHUNG":
    raise ValueError("Checkpoint khong hop le")

if cp["Su_dung_test"] is not False:
    raise ValueError("Da su dung Test")

duong_dan = file_nguon.relative_to(goc).as_posix()

if tinh_sha256(file_nguon) != cp["SHA256_dau_ra"][duong_dan]:
    raise ValueError("Sai SHA256 file nguon")

df = pd.read_csv(
    file_nguon,
    dtype={
        "Model": str,
        "Cap": str,
        "Panel": str
    }
)

mong_doi = {
    (model, cap, panel, fold)
    for model in cac_model
    for cap in cac_cap
    for panel in cac_panel
    for fold in range(1, 6)
}

thuc_te = set(
    df[["Model", "Cap", "Panel", "Fold"]]
    .itertuples(index=False, name=None)
)

if len(df) != 840 or thuc_te != mong_doi:
    raise ValueError("Sai so luot huan luyen")

cot_train = "Thoi_gian_train_s"
cot_predict = "Thoi_gian_predict_s"

gia_tri = df[[cot_train, cot_predict]].to_numpy()

if not np.isfinite(gia_tri).all():
    raise ValueError("Thoi gian khong hop le")

if (gia_tri < 0).any():
    raise ValueError("Thoi gian am")

if (df["So_validation"] <= 0).any():
    raise ValueError("Sai so mau validation")

df["Loai_panel"] = np.where(
    df["Panel"].isin(cac_panel_ref),
    "Tham_chieu",
    "AIM"
)

df["Tong_thoi_gian_s"] = (
    df[cot_train] + df[cot_predict]
)


# 1. Thoi gian theo Model - Cap - Panel

df_thoi_gian = (
    df.groupby(
        ["Model", "Cap", "Panel"],
        as_index=False
    )
    .agg(
        So_fold=("Fold", "count"),
        SNP_mean=("So_SNP", "mean"),
        SNP_min=("So_SNP", "min"),
        SNP_max=("So_SNP", "max"),
        So_mau_OOF=("So_validation", "sum"),
        Train_mean_s=(cot_train, "mean"),
        Train_std_s=(cot_train, "std"),
        Train_total_s=(cot_train, "sum"),
        Predict_mean_s=(cot_predict, "mean"),
        Predict_std_s=(cot_predict, "std"),
        Predict_total_s=(cot_predict, "sum")
    )
)

df_thoi_gian["Predict_moi_mau_ms"] = (
    1000 * df_thoi_gian["Predict_total_s"]
    / df_thoi_gian["So_mau_OOF"]
)

df_thoi_gian["Tong_thoi_gian_s"] = (
    df_thoi_gian["Train_total_s"]
    + df_thoi_gian["Predict_total_s"]
)

if len(df_thoi_gian) != 168:
    raise ValueError("Sai so to hop")


# 2. Tong thoi gian theo model

df_model = (
    df.groupby("Model", as_index=False)
    .agg(
        So_luot=("Fold", "count"),
        Train_total_s=(cot_train, "sum"),
        Predict_total_s=(cot_predict, "sum"),
        Tong_thoi_gian_s=("Tong_thoi_gian_s", "sum")
    )
)

df_model["Train_total_phut"] = (
    df_model["Train_total_s"] / 60
)

df_model["Predict_total_phut"] = (
    df_model["Predict_total_s"] / 60
)

df_model["Tong_thoi_gian_gio"] = (
    df_model["Tong_thoi_gian_s"] / 3600
)

df_model["Ty_trong_thoi_gian_pct"] = (
    100 * df_model["Tong_thoi_gian_s"]
    / df_model["Tong_thoi_gian_s"].sum()
)


# 3. Tong thoi gian theo Model va Cap

df_cap = (
    df.groupby(
        ["Model", "Cap"],
        as_index=False
    )
    .agg(
        So_luot=("Fold", "count"),
        Train_total_s=(cot_train, "sum"),
        Predict_total_s=(cot_predict, "sum"),
        Tong_thoi_gian_s=("Tong_thoi_gian_s", "sum")
    )
)

df_cap["Tong_thoi_gian_phut"] = (
    df_cap["Tong_thoi_gian_s"] / 60
)


# 4. Thoi gian theo loai panel

df_loai_panel = (
    df.groupby(
        ["Model", "Loai_panel"],
        as_index=False
    )
    .agg(
        So_luot=("Fold", "count"),
        Train_total_s=(cot_train, "sum"),
        Predict_total_s=(cot_predict, "sum"),
        Tong_thoi_gian_s=("Tong_thoi_gian_s", "sum")
    )
)

df_loai_panel["Tong_thoi_gian_phut"] = (
    df_loai_panel["Tong_thoi_gian_s"] / 60
)


# 5. So sanh thoi gian AIM va tham chieu

cac_dong = []

for model in cac_model:
    for cap in cac_cap:

        nhom = df_thoi_gian[
            (df_thoi_gian["Model"] == model)
            & (df_thoi_gian["Cap"] == cap)
        ].set_index("Panel")

        for aim in cac_panel_aim:
            for ref in cac_panel_ref:

                train_aim = nhom.loc[
                    aim, "Train_mean_s"
                ]

                train_ref = nhom.loc[
                    ref, "Train_mean_s"
                ]

                predict_aim = nhom.loc[
                    aim, "Predict_mean_s"
                ]

                predict_ref = nhom.loc[
                    ref, "Predict_mean_s"
                ]

                cac_dong.append({
                    "Model": model,
                    "Cap": cap,
                    "AIM": aim,
                    "Tham_chieu": ref,
                    "SNP_mean_AIM": nhom.loc[
                        aim, "SNP_mean"
                    ],
                    "SNP_mean_Ref": nhom.loc[
                        ref, "SNP_mean"
                    ],
                    "Train_AIM_s": train_aim,
                    "Train_Ref_s": train_ref,
                    "Ty_le_train": (
                        train_aim / train_ref
                        if train_ref > 0
                        else np.nan
                    ),
                    "Predict_AIM_s": predict_aim,
                    "Predict_Ref_s": predict_ref,
                    "Ty_le_predict": (
                        predict_aim / predict_ref
                        if predict_ref > 0
                        else np.nan
                    )
                })

df_so_sanh = pd.DataFrame(cac_dong)

if len(df_so_sanh) != 252:
    raise ValueError("Sai so luot so sanh")


# 6. Bang thoi gian huan luyen AIM

bang_train_aim = (
    df_thoi_gian[
        df_thoi_gian["Panel"].isin(cac_panel_aim)
    ]
    .groupby(["Cap", "Model"])["Train_mean_s"]
    .mean()
    .unstack()
    .reindex(
        index=cac_cap,
        columns=cac_model
    )
)

bang_predict_aim = (
    df_thoi_gian[
        df_thoi_gian["Panel"].isin(cac_panel_aim)
    ]
    .groupby(["Cap", "Model"])["Predict_mean_s"]
    .mean()
    .unstack()
    .reindex(
        index=cac_cap,
        columns=cac_model
    )
)


# 7. Luu ket qua

dau_ra.mkdir(parents=True, exist_ok=True)

cac_bang = {
    "thoi_gian_theo_to_hop.csv": df_thoi_gian,
    "tong_thoi_gian_theo_model.csv": df_model,
    "tong_thoi_gian_theo_cap.csv": df_cap,
    "thoi_gian_theo_loai_panel.csv": df_loai_panel,
    "so_sanh_thoi_gian_aim_ref.csv": df_so_sanh,
    "train_mean_aim.csv": bang_train_aim.reset_index(),
    "predict_mean_aim.csv": bang_predict_aim.reset_index()
}

for ten_file, bang in cac_bang.items():
    bang.to_csv(
        dau_ra / ten_file,
        index=False
    )


# 8. In ket qua

print("Tong thoi gian theo model:")

print(
    df_model[
        [
            "Model",
            "So_luot",
            "Train_total_phut",
            "Predict_total_phut",
            "Tong_thoi_gian_gio",
            "Ty_trong_thoi_gian_pct"
        ]
    ].round(4).to_string(index=False)
)

print("\nTrain AIM trung binh (giay):")
print(bang_train_aim.round(4).to_string())

print("\nPredict AIM trung binh (giay):")
print(bang_predict_aim.round(4).to_string())

print("\nTong thoi gian XGB theo Cap (phut):")

print(
    df_cap[df_cap["Model"] == "XGB"][
        ["Cap", "Tong_thoi_gian_phut"]
    ].round(4).to_string(index=False)
)

print(
    "\nTong thoi gian 4 model (gio):",
    round(df_model["Tong_thoi_gian_gio"].sum(), 4)
)
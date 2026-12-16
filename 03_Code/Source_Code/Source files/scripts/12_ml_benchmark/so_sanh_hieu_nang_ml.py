"""
So sanh hieu nang cua 4 mo hinh ML va 6 panel SNP.

Cong thuc:

1. Macro F1:
   Macro_F1 = (1/C) * sum(F1_c)

   F1_c = 2 * Precision_c * Recall_c
          / (Precision_c + Recall_c)

   C: so lop phan loai.
   c: lop thu c.

2. Trung binh 5 fold:
   F1_mean = sum(F1_i) / 5

3. Do lech chuan mau:
   F1_std = sqrt(sum((F1_i - F1_mean)^2) / 4)

4. Chenh lech hieu nang:
   Delta_F1 = F1_AIM - F1_Ref

   Delta_diem_phan_tram = Delta_F1 * 100

Phuong phap:
- Su dung ket qua ML Benchmark da kiem chung.
- So sanh 5 metric tren cung Cap va Panel.
- Xep hang theo Macro_F1_mean.
- Giu dong hang neu Macro F1 bang nhau.
- So sanh AIM voi panel tham chieu tren cung model.

Gia dinh:
- Cac model su dung cung thiet ke CV.
- Ket qua chi mang tinh mo ta.
- Khong kiem dinh y nghia thong ke.
- Khong chon model hay panel cuoi cung.
- Khong su dung Test.
"""

from pathlib import Path
import json
import hashlib

import pandas as pd


goc = Path(__file__).resolve().parents[2]

thu_muc = (
    goc / "data/processed/ml_benchmark"
    / "tong_hop/tat_ca_model"
)

dau_ra = thu_muc / "so_sanh_hieu_nang"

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

cac_metric = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]


def tinh_sha256(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


file_cp = thu_muc / "checkpoint.json"
file_nguon = thu_muc / "tong_hop_5_fold.csv"

with open(file_cp, encoding="utf-8") as f:
    cp = json.load(f)

if cp["Trang_thai"] != "DA_KIEM_CHUNG":
    raise ValueError("Checkpoint khong hop le")

if cp["Su_dung_test"] is not False:
    raise ValueError("Da su dung Test")

if cp["Da_tuning"] is not False:
    raise ValueError("Da tuning")

duong_dan = file_nguon.relative_to(goc).as_posix()

if tinh_sha256(file_nguon) != cp["SHA256_dau_ra"][duong_dan]:
    raise ValueError("Sai SHA256 file nguon")

df = pd.read_csv(
    file_nguon,
    dtype={
        "Cap": str,
        "Model": str,
        "Panel": str
    }
)

mong_doi = {
    (model, cap, panel)
    for model in cac_model
    for cap in cac_cap
    for panel in cac_panel
}

thuc_te = set(
    df[["Model", "Cap", "Panel"]]
    .itertuples(index=False, name=None)
)

if len(df) != 168 or thuc_te != mong_doi:
    raise ValueError("Sai so to hop")


# 1. Bang so sanh day du cac metric

cac_cot = [
    "Model", "Cap", "Panel",
    "So_fold",
    "SNP_mean", "SNP_min", "SNP_max"
]

for metric in cac_metric:
    cac_cot.extend([
        f"{metric}_mean",
        f"{metric}_std",
        f"{metric}_OOF"
    ])

df_hieu_nang = df[cac_cot].copy()


# 2. Xep hang model tren cung Cap va Panel

df_hieu_nang["Hang_model"] = (
    df_hieu_nang
    .groupby(["Cap", "Panel"])["Macro_F1_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)


# 3. Xep hang panel tren cung Model va Cap

df_hieu_nang["Hang_panel"] = (
    df_hieu_nang
    .groupby(["Model", "Cap"])["Macro_F1_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)


# 4. Xep hang toan bo 24 to hop trong moi Cap

df_hieu_nang["Hang_to_hop"] = (
    df_hieu_nang
    .groupby("Cap")["Macro_F1_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)


# 5. To hop AIM tot nhat cua tung model va Cap

df_aim = df_hieu_nang[
    df_hieu_nang["Panel"].isin(cac_panel_aim)
].copy()

df_aim["Hang_AIM"] = (
    df_aim
    .groupby(["Model", "Cap"])["Macro_F1_mean"]
    .rank(method="min", ascending=False)
    .astype(int)
)

df_aim_tot_nhat = df_aim[
    df_aim["Hang_AIM"] == 1
].copy()


# 6. To hop tot nhat cua moi Cap

df_tot_nhat = df_hieu_nang[
    df_hieu_nang["Hang_to_hop"] == 1
].copy()


# 7. So sanh AIM voi panel tham chieu

cac_dong = []

for model in cac_model:
    for cap in cac_cap:

        nhom = df_hieu_nang[
            (df_hieu_nang["Model"] == model)
            & (df_hieu_nang["Cap"] == cap)
        ].set_index("Panel")

        for aim in cac_panel_aim:
            for ref in cac_panel_ref:

                f1_aim = nhom.loc[
                    aim, "Macro_F1_mean"
                ]

                f1_ref = nhom.loc[
                    ref, "Macro_F1_mean"
                ]

                delta = f1_aim - f1_ref

                cac_dong.append({
                    "Model": model,
                    "Cap": cap,
                    "AIM": aim,
                    "Tham_chieu": ref,
                    "Macro_F1_AIM": f1_aim,
                    "Macro_F1_Ref": f1_ref,
                    "Delta_F1": delta,
                    "Delta_diem_phan_tram": delta * 100
                })

df_so_sanh = pd.DataFrame(cac_dong)

if len(df_so_sanh) != 252:
    raise ValueError("Sai so luot so sanh")


# 8. Tao bang Macro F1 de so sanh 4 model

bang_f1 = (
    df_hieu_nang
    .pivot(
        index=["Cap", "Panel"],
        columns="Model",
        values="Macro_F1_mean"
    )
    .reindex(
        pd.MultiIndex.from_product(
            [cac_cap, cac_panel],
            names=["Cap", "Panel"]
        )
    )
    .reindex(columns=cac_model)
)

bang_aim = (
    df_aim
    .groupby(["Cap", "Model"])["Macro_F1_mean"]
    .max()
    .unstack()
    .reindex(index=cac_cap, columns=cac_model)
)


# 9. Luu ket qua

dau_ra.mkdir(parents=True, exist_ok=True)

cac_bang = {
    "so_sanh_5_metric.csv": df_hieu_nang,
    "aim_tot_nhat_theo_model.csv": df_aim_tot_nhat,
    "to_hop_tot_nhat_theo_cap.csv": df_tot_nhat,
    "so_sanh_aim_tham_chieu.csv": df_so_sanh,
    "macro_f1_4_model.csv": bang_f1.reset_index(),
    "macro_f1_aim_tot_nhat.csv": bang_aim.reset_index()
}

for ten_file, bang in cac_bang.items():
    bang.to_csv(
        dau_ra / ten_file,
        index=False
    )


# 10. In ket qua chinh

print("So to hop danh gia:", len(df_hieu_nang))
print("So so sanh AIM - Ref:", len(df_so_sanh))

print("\nMacro F1 AIM tot nhat:")
print(bang_aim.round(6).to_string())

print("\nTo hop tot nhat theo Cap:")

print(
    df_tot_nhat[
        [
            "Cap", "Model", "Panel",
            "SNP_mean",
            "Accuracy_mean",
            "Macro_F1_mean",
            "Macro_F1_std"
        ]
    ].round(6).to_string(index=False)
)

print("\nSo sanh AIM - Ref:")

print("AIM cao hon:", (df_so_sanh["Delta_F1"] > 0).sum())
print("AIM bang:", (df_so_sanh["Delta_F1"] == 0).sum())
print("AIM thap hon:", (df_so_sanh["Delta_F1"] < 0).sum())
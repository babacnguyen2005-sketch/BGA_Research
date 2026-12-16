"""
Thong ke SNP duoc XGBoost su dung.

1. Ty le SNP duoc su dung:
   R = 100 * N_used / N_input

   N_used: so SNP xuat hien trong cac node chia.
   N_input: tong so SNP dau vao.

2. So SNP trung binh qua 5 fold:
   N_mean = sum(N_used_i) / 5

3. Jaccard Index:
   J(A, B) = |A giao B| / |A hop B|

4. Jaccard trung binh:
   J_mean = sum(J(S_i, S_j)) / 10, i < j

   S_i: tap SNP duoc su dung tai fold i.
   10: so cap fold khac nhau trong 5 fold.

5. Gain:
   Gain_j = Total_gain_j / So_luot_chia_j

   Gain: muc cai thien objective trung binh
   tai cac node su dung SNP j.

Phuong phap:
- Doc SNP da duoc XGBoost su dung.
- Kiem tra SHA256 voi checkpoint huan luyen.
- Doi chieu so SNP voi metrics.
- Thong ke so SNP va do on dinh qua 5 fold.

Gia dinh:
- SNP duoc su dung neu xuat hien trong node chia.
- Jaccard duoc tinh theo dinh danh SNP.
- Feature importance khong phai bang chung nhan qua.
- SNP duoc su dung khong dong nghia SNP toi uu.
- Khong huan luyen lai, khong su dung Test.
"""

from pathlib import Path
from itertools import combinations
import json
import hashlib

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

thu_muc_ml = goc / "data/processed/ml_benchmark"

thu_muc_xgb = thu_muc_ml / "XGB"

thu_muc_tong_hop = thu_muc_ml / "tong_hop/XGB"

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

cac_panel = [
    "Gabara5", "Kidd55", "Seldin128",
    "GST", "In", "MI"
]


def tinh_sha256(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def doc_json(file):
    with open(file, encoding="utf-8") as f:
        return json.load(f)


def kiem_tra_sha256(file, cp):
    cac_ma_bam = [
        ma_bam
        for duong_dan, ma_bam
        in cp["SHA256_dau_ra"].items()
        if Path(duong_dan).name == file.name
    ]

    if len(cac_ma_bam) != 1:
        raise ValueError(f"Thieu SHA256: {file}")

    if tinh_sha256(file) != cac_ma_bam[0]:
        raise ValueError(f"Sai SHA256: {file}")


file_metrics = (
    thu_muc_tong_hop / "metrics_theo_fold.csv"
)

cp_tong_hop = doc_json(
    thu_muc_tong_hop / "checkpoint.json"
)

if cp_tong_hop["Trang_thai"] != "DA_KIEM_CHUNG":
    raise ValueError("Checkpoint tong hop khong hop le")

kiem_tra_sha256(file_metrics, cp_tong_hop)

df_metrics = pd.read_csv(
    file_metrics,
    dtype={"Cap": str, "Panel": str}
)

if len(df_metrics) != 210:
    raise ValueError("Sai so luot XGB")

if df_metrics.duplicated(
    ["Cap", "Panel", "Fold"]
).any():
    raise ValueError("Trung to hop XGB")

df_metrics = df_metrics.set_index(
    ["Cap", "Panel", "Fold"]
)

cac_dong = []

for cap in cac_cap:
    for panel in cac_panel:

        cac_tap_snp = []
        cac_so_snp = []
        cac_ty_le = []
        cac_so_snp_input = []
        cac_so_luot_chia = []

        for fold in range(1, 6):

            thu_muc = (
                thu_muc_xgb
                / f"fold{fold}"
                / cap
                / panel
            )

            cp = doc_json(
                thu_muc / "checkpoint.json"
            )

            if cp["Trang_thai"] != "DA_KIEM_CHUNG":
                raise ValueError(f"Checkpoint loi: {thu_muc}")

            if cp["Su_dung_test"] is not False:
                raise ValueError("Da su dung Test")

            file_snp = (
                thu_muc / "snp_duoc_su_dung.csv"
            )

            kiem_tra_sha256(file_snp, cp)

            df_snp = pd.read_csv(
                file_snp,
                dtype={"SNP": str}
            )

            dong = df_metrics.loc[
                (cap, panel, fold)
            ]

            so_snp_input = int(dong["So_SNP"])

            so_snp_used = int(
                dong["So_SNP_su_dung"]
            )

            if df_snp["SNP"].isna().any():
                raise ValueError("SNP bi thieu")

            if not df_snp["SNP"].is_unique:
                raise ValueError("Trung SNP")

            if len(df_snp) != so_snp_used:
                raise ValueError("Sai so SNP su dung")

            if not 0 <= so_snp_used <= so_snp_input:
                raise ValueError("So SNP khong hop le")

            if so_snp_input <= 0:
                raise ValueError("Khong co SNP dau vao")

            file_input = (
                thu_muc / "danh_sach_snp.txt"
            )

            kiem_tra_sha256(file_input, cp)

            tap_input = set(
                file_input.read_text(
                    encoding="utf-8"
                ).splitlines()
            )

            tap_snp = set(df_snp["SNP"])

            if len(tap_input) != so_snp_input:
                raise ValueError("Sai so SNP dau vao")

            if not tap_snp.issubset(tap_input):
                raise ValueError("SNP nam ngoai panel")

            if (df_snp["So_luot_chia"] <= 0).any():
                raise ValueError("So luot chia khong hop le")

            ty_le = 100 * so_snp_used / so_snp_input

            if not np.isclose(
                ty_le,
                dong["Ty_le_SNP_su_dung_pct"],
                atol=1e-6,
                rtol=0
            ):
                raise ValueError("Sai ty le SNP su dung")

            cac_tap_snp.append(tap_snp)
            cac_so_snp.append(so_snp_used)
            cac_ty_le.append(ty_le)
            cac_so_snp_input.append(so_snp_input)

            cac_so_luot_chia.append(
                df_snp["So_luot_chia"].sum()
            )

        tap_giao = set.intersection(*cac_tap_snp)
        tap_hop = set.union(*cac_tap_snp)

        cac_jaccard = []

        for a, b in combinations(cac_tap_snp, 2):
            hop = a | b

            jaccard = (
                len(a & b) / len(hop)
                if hop else np.nan
            )

            cac_jaccard.append(jaccard)

        cac_dong.append({
            "Model": "XGB",
            "Cap": cap,
            "Panel": panel,
            "So_fold": 5,
            "SNP_input_mean": np.mean(cac_so_snp_input),
            "SNP_mean": np.mean(cac_so_snp),
            "SNP_min": min(cac_so_snp),
            "SNP_max": max(cac_so_snp),
            "Ty_le_SNP_mean_pct": np.mean(cac_ty_le),
            "So_luot_chia_mean": np.mean(cac_so_luot_chia),
            "SNP_giao_5_fold": len(tap_giao),
            "SNP_hop_5_fold": len(tap_hop),
            "Jaccard_mean": np.mean(cac_jaccard)
        })

df = pd.DataFrame(cac_dong)

if len(df) != 42:
    raise ValueError("Sai so to hop")

df.to_csv(
    thu_muc_tong_hop / "thong_ke_snp_xgb.csv",
    index=False
)

print("So to hop:", len(df))

print(
    df[df["Panel"].isin(["GST", "In", "MI"])][
        [
            "Cap",
            "Panel",
            "SNP_input_mean",
            "SNP_mean",
            "Ty_le_SNP_mean_pct",
            "SNP_giao_5_fold",
            "SNP_hop_5_fold",
            "Jaccard_mean"
        ]
    ].round(6).to_string(index=False)
)
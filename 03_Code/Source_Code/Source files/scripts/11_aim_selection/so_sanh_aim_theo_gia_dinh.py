"""
Đánh giá độ ổn định của AIM Scoring giữa tập Training
đầy đủ và tập đại diện gia đình.

1. Spearman Correlation:

    rho = corr(rank_full, rank_rep)

    Sử dụng average rank khi các SNP bằng điểm nhau.

2. Mean Absolute Error:

    MAE = sum(abs(score_full - score_rep)) / n

3. Rank Shift:

    Rank_shift = abs(rank_full - rank_rep)

    Rank_shift_pct = Rank_shift / (n - 1) * 100

4. Jaccard Similarity:

    J = |A giao B| / |A hop B|

5. Tỷ lệ giữ lại SNP:

    Retention = |A giao B| / |A| * 100

6. Thay đổi điểm trung bình:

    Delta_mean = mean_rep - mean_full

    Delta_pct = Delta_mean / mean_full * 100

Trong đó:
    full: Training đầy đủ.
    rep: Tập đại diện gia đình.
    A: Tập SNP điểm cao trên Training đầy đủ.
    B: Tập SNP điểm cao trên tập đại diện.
    n: Tổng số SNP.

Giữ nguyên danh sách SNP của Training Fold 1.
Không lọc lại MAC và không loại SNP dựa trên kết quả.
"""

from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

nst = 22
fold = 1

aim = goc / "data/processed/aim_selection"

thu_muc = aim / f"theo_gia_dinh/chr{nst}_fold{fold}"

file_cp = thu_muc / "checkpoint.json"
cp = doc_json(file_cp)

assert cp["NST"] == nst
assert cp["Fold"] == fold
assert cp["Loc_lai_MAC"] is False

hash_nguon = {}


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        if ten not in hash_nguon:
            hash_nguon[ten] = tinh_sha256(goc / ten)

        assert hash_nguon[ten] == ma_bam, ten


# Kiểm tra dữ liệu của bước 7.6a
for nhom in [
    "SHA256_nguon",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    kiem_tra_hash(cp[nhom])

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)

assert khoa["QC_genome"]["Trang_thai"] == "DA_CO_DINH"
assert khoa["QC_genome"]["MAC_toi_thieu"] == 5

file_dai_dien = (
    thu_muc / f"chr{nst}_fold{fold}_diem_aim_dai_dien.csv"
)

assert file_dai_dien.relative_to(goc).as_posix() in (
    cp["SHA256_dau_ra"]
)

dai_dien = pd.read_csv(
    file_dai_dien,
    float_precision="round_trip"
)

so_snp = len(dai_dien)

assert so_snp == cp["So_SNP"]
assert dai_dien["VariantID"].is_unique
assert not dai_dien.isna().any().any()

cot_snp = ["VariantID", "REF", "ALT", "MAC"]

cot_diem = [
    "GST_5", "GST_26",
    "In_5", "In_26",
    "MI_5", "MI_26"
]

# Đọc điểm của Training đầy đủ
bang_diem = []

for pp in ["GST", "In", "MI"]:
    file = (
        aim / pp.lower()
        / f"chr{nst}_fold{fold}_{pp.lower()}.csv"
    )

    assert file.relative_to(goc).as_posix() in hash_nguon

    df = pd.read_csv(
        file,
        float_precision="round_trip"
    )

    assert len(df) == so_snp
    assert df["VariantID"].is_unique

    assert df[cot_snp].equals(
        dai_dien[cot_snp]
    )

    bang_diem.append(
        df[[f"{pp}_5", f"{pp}_26"]]
    )

day_du = pd.concat(bang_diem, axis=1)
diem_dai_dien = dai_dien[cot_diem].copy()

assert np.isfinite(day_du.to_numpy()).all()
assert np.isfinite(diem_dai_dien.to_numpy()).all()

mac = dai_dien["MAC_dai_dien"].to_numpy()

assert (mac >= 0).all()
assert (mac <= dai_dien["MAC"].to_numpy()).all()

assert int((mac == 0).sum()) == (
    cp["So_SNP_MAC_dai_dien_0"]
)

assert int((mac >= 5).sum()) == (
    cp["So_SNP_MAC_dai_dien_ge_5"]
)

assert np.allclose(
    diem_dai_dien.loc[mac == 0].to_numpy(),
    0,
    atol=1e-12
)

ty_le_top = [0.1, 0.5, 1, 2, 5, 10]

ket_qua_diem = []
ket_qua_top = []
ket_qua_mac = []


def spearman(a, b):
    return a.rank(method="average").corr(
        b.rank(method="average")
    )


def lay_top(x, k):
    nguong = np.partition(x, len(x) - k)[len(x) - k]

    return x >= nguong


for ten in cot_diem:
    a = day_du[ten]
    b = diem_dai_dien[ten]

    hang_a = a.rank(
        ascending=False,
        method="average"
    )

    hang_b = b.rank(
        ascending=False,
        method="average"
    )

    rho = hang_a.corr(hang_b)

    chenh_lech = b - a

    rank_shift = (
        (hang_a - hang_b).abs()
        / (so_snp - 1) * 100
    )

    mean_a = float(a.mean())
    mean_b = float(b.mean())

    # Khảo sát riêng những SNP vẫn đạt MAC >= 5
    rho_mac5 = spearman(
        a[mac >= 5],
        b[mac >= 5]
    )

    ket_qua_diem.append({
        "Phuong_phap": ten,
        "Mean_day_du": mean_a,
        "Mean_dai_dien": mean_b,
        "Delta_mean": mean_b - mean_a,
        "Delta_pct": (
            (mean_b - mean_a) / mean_a * 100
        ),
        "MAE": float(chenh_lech.abs().mean()),
        "Spearman": rho,
        "Spearman_MAC_ge_5": rho_mac5,
        "Rank_shift_median_pct": float(
            rank_shift.median()
        ),
        "Rank_shift_P95_pct": float(
            rank_shift.quantile(0.95)
        )
    })

    # Khảo sát từng nhóm MAC đại diện
    cac_nhom_mac = {
        "MAC_0": mac == 0,
        "MAC_1_4": (mac >= 1) & (mac < 5),
        "MAC_ge_5": mac >= 5
    }

    for nhom, mask in cac_nhom_mac.items():
        ket_qua_mac.append({
            "Phuong_phap": ten,
            "Nhom_MAC": nhom,
            "So_SNP": int(mask.sum()),
            "Mean_day_du": float(a[mask].mean()),
            "Mean_dai_dien": float(b[mask].mean()),
            "MAE": float(
                chenh_lech[mask].abs().mean()
            )
        })

    # So sánh các tập SNP điểm cao
    for ty_le in ty_le_top:
        k = math.ceil(so_snp * ty_le / 100)

        mask_a = lay_top(a.to_numpy(), k)
        mask_b = lay_top(b.to_numpy(), k)

        so_a = int(mask_a.sum())
        so_b = int(mask_b.sum())

        giao = int((mask_a & mask_b).sum())
        hop = int((mask_a | mask_b).sum())

        assert so_a >= k
        assert so_b >= k
        assert hop == so_a + so_b - giao

        ket_qua_top.append({
            "Phuong_phap": ten,
            "Top_pct": ty_le,
            "So_SNP_day_du": so_a,
            "So_SNP_dai_dien": so_b,
            "Giao": giao,
            "Hop": hop,
            "Jaccard": giao / hop,
            "Retention_pct": giao / so_a * 100,
            "Top_day_du_MAC_0": int(
                (mask_a & (mac == 0)).sum()
            ),
            "Top_day_du_MAC_lt_5": int(
                (mask_a & (mac < 5)).sum()
            )
        })

df_diem = pd.DataFrame(ket_qua_diem)
df_top = pd.DataFrame(ket_qua_top)
df_mac = pd.DataFrame(ket_qua_mac)

assert len(df_diem) == 6
assert len(df_top) == 36
assert len(df_mac) == 18

assert (df_top["Jaccard"].between(0, 1)).all()

file_diem = thu_muc / "so_sanh_diem.csv"
file_top = thu_muc / "so_sanh_top.csv"
file_mac = thu_muc / "so_sanh_theo_mac.csv"

df_diem.to_csv(file_diem, index=False)
df_top.to_csv(file_top, index=False)
df_mac.to_csv(file_mac, index=False)

ghi_json(
    thu_muc / "so_sanh_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_ca_the_training": cp["So_ca_the_training"],
        "So_ca_the_dai_dien": cp["So_ca_the_dai_dien"],
        "So_SNP": so_snp,
        "Ty_le_top": ty_le_top,
        "Loc_lai_MAC": False,
        "Dong_diem": "Giu_toan_bo_tai_ranh_gioi",
        "SHA256_nguon": bam_cac_file([
            file_cp, file_dai_dien, file_khoa,
            *[
                aim / pp.lower()
                / f"chr{nst}_fold{fold}_{pp.lower()}.csv"
                for pp in ["GST", "In", "MI"]
            ]
        ]),
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_diem, file_top, file_mac
        ])
    }
)

print("Số SNP:", so_snp)

print("\nSo sánh điểm AIM")
print(df_diem.round(6).to_string(index=False))

print("\nJaccard")
print(
    df_top.pivot(
        index="Top_pct",
        columns="Phuong_phap",
        values="Jaccard"
    )[cot_diem].round(6).to_string()
)

print("\nTop 1%")
print(
    df_top.loc[
        df_top["Top_pct"] == 1
    ].round(6).to_string(index=False)
)
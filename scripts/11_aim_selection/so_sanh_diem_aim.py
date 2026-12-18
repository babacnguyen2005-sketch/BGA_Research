"""
So sánh các phương pháp AIM Scoring.

1. Spearman Rank Correlation:

    rho = corr(rank_A, rank_B)

    Nếu không có đồng hạng:

    rho = 1 - 6 * sum(d_i ** 2) / (n * (n ** 2 - 1))

    d_i: Chênh lệch thứ hạng của SNP i.
    n: Tổng số SNP.

    rho = 1: Cùng thứ hạng.
    rho = 0: Không có tương quan thứ hạng.
    rho = -1: Thứ hạng ngược nhau.

    Sử dụng average rank khi các SNP bằng điểm nhau.

2. Jaccard Similarity:

    J(A, B) = |A giao B| / |A hop B|

3. Kết hợp các phương pháp:

    Union = GST hop In hop MI

    Majority = SNP được ít nhất 2 phương pháp chọn

    Intersection = GST giao In giao MI

4. Khảo sát Top theo tỷ lệ:

    k = ceil(n * ty_le / 100)

    Giữ tất cả SNP có điểm >= điểm của SNP thứ k.

    Nếu đồng điểm tại ranh giới thì giữ toàn bộ.

Chỉ khảo sát chr22, Training Fold 1.
Không áp dụng bộ lọc AIM chính thức.
"""

from pathlib import Path
from itertools import combinations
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
dau_ra = aim / "so_sanh"

dau_ra.mkdir(parents=True, exist_ok=True)

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)

assert khoa["QC_genome"]["Trang_thai"] == "DA_CO_DINH"

phuong_phap = ["GST", "In", "MI"]
cac_cap = [5, 26]

ty_le_top = [0.1, 0.5, 1, 2, 5, 10]

cot_snp = ["VariantID", "REF", "ALT", "MAC"]

hash_da_kiem_tra = {}


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        if ten not in hash_da_kiem_tra:
            hash_da_kiem_tra[ten] = tinh_sha256(goc / ten)

        assert hash_da_kiem_tra[ten] == ma_bam, ten


# Kiểm tra nguồn dữ liệu
file_cp_mi = aim / "mi" / f"chr{nst}_fold{fold}_checkpoint.json"
cp_mi = doc_json(file_cp_mi)

assert cp_mi["NST"] == nst
assert cp_mi["Fold"] == fold
assert cp_mi["Kiem_tra_MI_ge_In"] is True

for nhom in [
    "SHA256_nguon",
    "SHA256_genotype_count",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    kiem_tra_hash(cp_mi[nhom])

so_snp_du_kien = cp_mi["So_SNP_tinh_diem"]

cac_file_nguon = [file_khoa, file_cp_mi]
bang_diem = {}

for pp in phuong_phap:
    thu_muc = aim / pp.lower()

    file_cp = (
        thu_muc / f"chr{nst}_fold{fold}_checkpoint.json"
    )

    file_csv = (
        thu_muc / f"chr{nst}_fold{fold}_{pp.lower()}.csv"
    )

    if pp != "MI":
        assert file_cp.relative_to(goc).as_posix() in (
            cp_mi["SHA256_nguon"]
        )

    cp = doc_json(file_cp)

    assert cp["NST"] == nst
    assert cp["Fold"] == fold
    assert cp["So_ca_the"] == cp_mi["So_ca_the"]
    assert cp["So_SNP_tinh_diem"] == so_snp_du_kien

    assert cp["MAC_toi_thieu"] == (
        khoa["QC_genome"]["MAC_toi_thieu"]
    )

    kiem_tra_hash(cp["SHA256_dau_ra"])

    assert file_csv.relative_to(goc).as_posix() in (
        cp["SHA256_dau_ra"]
    )

    df = pd.read_csv(
        file_csv,
        float_precision="round_trip"
    )

    cot_du_kien = [
        *cot_snp, f"{pp}_5", f"{pp}_26"
    ]

    assert list(df.columns) == cot_du_kien
    assert len(df) == so_snp_du_kien
    assert df["VariantID"].is_unique
    assert not df.isna().any().any()

    bang_diem[pp] = df

    cac_file_nguon.extend([file_cp, file_csv])

# Đối chiếu VariantID, REF, ALT và MAC
for pp in ["In", "MI"]:
    assert bang_diem["GST"][cot_snp].equals(
        bang_diem[pp][cot_snp]
    )

diem = pd.concat(
    [
        bang_diem[pp][[f"{pp}_5", f"{pp}_26"]]
        for pp in phuong_phap
    ],
    axis=1
)

so_snp = len(diem)

assert so_snp == so_snp_du_kien
assert np.isfinite(diem.to_numpy()).all()

# Kiểm tra miền giá trị
gioi_han = {
    "GST": 1.0,
    "In": math.log(2),
    "MI": math.log(3)
}

for pp in phuong_phap:
    for cap in cac_cap:
        x = diem[f"{pp}_{cap}"]

        assert (x >= 0).all()
        assert (x <= gioi_han[pp] + 1e-12).all()

for cap in cac_cap:
    assert (
        diem[f"MI_{cap}"] + 1e-12
        >= diem[f"In_{cap}"]
    ).all()

# Spearman Correlation
thu_hang = diem.rank(
    ascending=False,
    method="average"
)

spearman = thu_hang.corr()

assert np.isfinite(spearman.to_numpy()).all()

file_spearman = (
    dau_ra / f"chr{nst}_fold{fold}_spearman.csv"
)

spearman.to_csv(
    file_spearman,
    index_label="Phuong_phap"
)

# Thống kê phân bố điểm
cac_phan_vi = [
    0, 0.25, 0.5, 0.75,
    0.90, 0.95, 0.99, 0.999, 1
]

phan_vi = diem.quantile(cac_phan_vi)

phan_vi.index = [
    p * 100 for p in cac_phan_vi
]

file_phan_vi = (
    dau_ra / f"chr{nst}_fold{fold}_phan_vi.csv"
)

phan_vi.to_csv(
    file_phan_vi,
    index_label="Percentile"
)

# Sắp xếp điểm một lần cho mỗi phương pháp
diem_giam_dan = {
    ten: np.sort(diem[ten].to_numpy())[::-1]
    for ten in diem.columns
}


def tinh_jaccard(a, b):
    giao = int(np.count_nonzero(a & b))
    hop = int(np.count_nonzero(a | b))

    return giao, hop, giao / hop if hop else 1.0


ket_qua_top = []
ket_qua_giao = []
ket_qua_ket_hop = []

for cap in cac_cap:
    for ty_le in ty_le_top:
        k = math.ceil(so_snp * ty_le / 100)

        mat_na = {}
        so_luong = {}

        for pp in phuong_phap:
            ten = f"{pp}_{cap}"

            nguong = float(diem_giam_dan[ten][k - 1])

            mask = (
                diem[ten].to_numpy() >= nguong
            )

            so_giu = int(np.count_nonzero(mask))

            assert so_giu >= k

            mat_na[pp] = mask
            so_luong[pp] = so_giu

            ket_qua_top.append({
                "So_nhom": cap,
                "Top_pct": ty_le,
                "Phuong_phap": pp,
                "So_SNP_muc_tieu": k,
                "Nguong_diem": nguong,
                "So_SNP_thuc_te": so_giu,
                "Ty_le_thuc_te_pct": 100 * so_giu / so_snp
            })

        for a, b in combinations(phuong_phap, 2):
            giao, hop, j = tinh_jaccard(
                mat_na[a], mat_na[b]
            )

            ket_qua_giao.append({
                "So_nhom": cap,
                "Top_pct": ty_le,
                "Phuong_phap_A": a,
                "Phuong_phap_B": b,
                "Giao": giao,
                "Hop": hop,
                "Jaccard": j
            })

        so_phuong_phap = sum(
            mat_na[pp].astype(np.uint8)
            for pp in phuong_phap
        )

        dem = np.bincount(
            so_phuong_phap,
            minlength=4
        )

        union = int(dem[1] + dem[2] + dem[3])
        majority = int(dem[2] + dem[3])
        intersection = int(dem[3])

        assert int(dem.sum()) == so_snp

        assert (
            int(dem[1] + 2 * dem[2] + 3 * dem[3])
            == sum(so_luong.values())
        )

        assert intersection <= majority <= union

        ket_qua_ket_hop.append({
            "So_nhom": cap,
            "Top_pct": ty_le,
            "GST": so_luong["GST"],
            "In": so_luong["In"],
            "MI": so_luong["MI"],
            "Chi_mot_phuong_phap": int(dem[1]),
            "Dung_hai_phuong_phap": int(dem[2]),
            "Union": union,
            "Majority": majority,
            "Intersection": intersection
        })

df_top = pd.DataFrame(ket_qua_top)
df_giao = pd.DataFrame(ket_qua_giao)
df_ket_hop = pd.DataFrame(ket_qua_ket_hop)

file_top = (
    dau_ra / f"chr{nst}_fold{fold}_nguong_top.csv"
)

file_giao = (
    dau_ra / f"chr{nst}_fold{fold}_jaccard.csv"
)

file_ket_hop = (
    dau_ra / f"chr{nst}_fold{fold}_ket_hop.csv"
)

df_top.to_csv(file_top, index=False)
df_giao.to_csv(file_giao, index=False)
df_ket_hop.to_csv(file_ket_hop, index=False)

assert len(df_top) == 36
assert len(df_giao) == 36
assert len(df_ket_hop) == 12

ghi_json(
    dau_ra / f"chr{nst}_fold{fold}_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_SNP": so_snp,
        "Phuong_phap": phuong_phap,
        "So_nhom": cac_cap,
        "Ty_le_top": ty_le_top,
        "Spearman": "Average rank",
        "Dong_diem": "Giu_toan_bo_tai_ranh_gioi",
        "Ap_dung_bo_loc": False,
        "SHA256_nguon": bam_cac_file(
            set(cac_file_nguon)
        ),
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_spearman,
            file_phan_vi,
            file_top,
            file_giao,
            file_ket_hop
        ])
    }
)

print("Số SNP:", so_snp)

print("\nSpearman")
print(spearman.round(6).to_string())

print("\nPercentile")
print(
    phan_vi.round(6).to_string()
)

print("\nSo sánh tập SNP")
print(
    df_ket_hop.to_string(index=False)
)

print("\nJaccard Top 1%")
print(
    df_giao.loc[
        df_giao["Top_pct"] == 1
    ].round(6).to_string(index=False)
)
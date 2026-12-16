"""
Tổng hợp và kiểm chứng LD pruning toàn genome.

1. Số SNP toàn genome:

    N_genome = sum(N_chr)

2. Tỷ lệ giảm SNP:

    Reduction = (1 - N_keep / N_initial) * 100

3. Jaccard Similarity:

    J(A, B) = |A giao B| / |A hop B|

4. Jaccard toàn genome:

    J_genome = sum(Intersection_chr) / sum(Union_chr)

Không lấy trung bình Jaccard của 22 NST.

5. Trung bình Jaccard giữa các fold:

    J_mean = sum(J_ab) / 10

    10 = C(5, 2)

6. Khôi phục Top riêng:

    Keep_top = Keep_union giao Top_method

Trong đó:
    N_chr: Số SNP trên từng NST.
    N_initial: Số SNP trước pruning.
    N_keep: Số SNP sau pruning.
    A, B: Hai tập SNP cần so sánh.
    a, b: Hai fold khác nhau.

Kiểm tra:
    5 fold, 22 NST, 7 cấp phân loại.
    770 tổ hợp.
    20790 lượt Greedy pruning.
    1890 cấu hình panel trên 5 fold.
    3780 phép so sánh Jaccard giữa các fold.

Không chạy lại PLINK.
Không sử dụng Validation và Test.
Không sử dụng giao giữa các fold để lọc SNP.
Chưa cố định ngưỡng LD và kích thước panel.
"""

from pathlib import Path
from itertools import combinations, product
from collections import defaultdict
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

aim = goc / "data/processed/aim_selection"

thu_muc_ld = aim / "ld_genome"
thu_muc_uv = aim / "ung_vien_genome"

thu_muc = thu_muc_ld / "tong_hop"

cac_fold = list(range(1, 6))
cac_nst = list(range(1, 23))

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

phuong_phap = ["GST", "In", "MI"]

cac_muc = [1, 5, 10]

cac_cau_hinh = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

cac_chien_luoc = ["Union", "Top_rieng"]

cac_cap_fold = list(
    combinations(cac_fold, 2)
)

hash_nguon = {}

cac_file_dau_ra = []

ket_qua_nst = []
ket_qua_mac = []

dem_jaccard = defaultdict(
    lambda: np.zeros(4, dtype=np.int64)
)


def lay_hash(file):
    ten = file.relative_to(goc).as_posix()

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    return hash_nguon[ten]


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        assert lay_hash(goc / ten) == ma_bam, ten


def kiem_tra_file(file, ds):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten
    assert lay_hash(file) == ds[ten], ten


def luu_csv(df, ten):
    file = thu_muc / ten

    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(file_tam, index=False)

    file_tam.replace(file)

    cac_file_dau_ra.append(file)


def doc_bool(df, ten):
    cot = df[ten]

    if len(cot) == 0:
        return np.empty(0, dtype=bool)

    assert pd.api.types.is_bool_dtype(cot), ten

    return cot.to_numpy(dtype=bool)


# Kiểm tra đủ checkpoint trước khi tổng hợp
cac_file_can_co = [
    thu_muc_uv / f"fold{fold}/checkpoint.json"
    for fold in cac_fold
]

for fold, cap, nst in product(
    cac_fold, cac_cap, cac_nst
):
    cac_file_can_co.append(
        thu_muc_ld
        / f"fold{fold}/{cap}/chr{nst}/checkpoint.json"
    )

file_thieu = [
    file for file in cac_file_can_co
    if not file.is_file()
]

if file_thieu:

    for file in file_thieu:
        print(file.relative_to(goc))

    raise SystemExit(
        f"Thiếu {len(file_thieu)} checkpoint."
    )

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_cp_tong_hop = thu_muc / "checkpoint.json"

if file_cp_tong_hop.exists():
    raise SystemExit(
        "Checkpoint tổng hợp đã tồn tại."
    )


# Kiểm tra các tập ứng viên của 5 fold
cp_ung_vien = {}
bang_ung_vien = {}

file_cv = splits / "cv_folds.csv"

for fold in cac_fold:

    thu_muc_fold = (
        thu_muc_uv / f"fold{fold}"
    )

    file_cp = thu_muc_fold / "checkpoint.json"

    cp = doc_json(file_cp)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["Fold"] == fold
    assert cp["So_NST"] == 22
    assert cp["So_cap_phan_loai"] == 7
    assert cp["So_file_ung_vien"] == 154
    assert cp["Xep_hang_toan_genome"] is True
    assert cp["Da_LD_pruning"] is False
    assert cp["Top_pct"] == [0.1, 0.5, 1.0]

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:
        kiem_tra_hash(cp[nhom])

    kiem_tra_file(
        file_cv,
        cp["SHA256_nguon"]
    )

    file_bang = (
        thu_muc_fold / "tong_hop_ung_vien.csv"
    )

    kiem_tra_file(
        file_bang,
        cp["SHA256_dau_ra"]
    )

    bang_ung_vien[fold] = pd.read_csv(
        file_bang,
        dtype={"Cap": str}
    )

    assert len(bang_ung_vien[fold]) == 21

    cp_ung_vien[fold] = cp

    lay_hash(file_cp)


# Xác định tập mẫu đúng của từng fold
cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique

cac_nhom_mau = {}

for fold in cac_fold:

    mau = cv.loc[
        cv["CV_Fold"] != fold
    ]

    for cap in cac_cap:

        if cap in ["5", "26"]:
            tap_mau = set(mau["SampleID"])
        else:
            tap_mau = set(
                mau.loc[
                    mau["Superpopulation"] == cap,
                    "SampleID"
                ]
            )

        cac_nhom_mau[(fold, cap)] = tap_mau


# Kiểm tra từng tổ hợp LD
def doc_ket_qua(fold, cap, nst):

    thu_muc_to_hop = (
        thu_muc_ld
        / f"fold{fold}/{cap}/chr{nst}"
    )

    file_cp = thu_muc_to_hop / "checkpoint.json"

    cp = doc_json(file_cp)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["Fold"] == fold
    assert cp["Cap"] == cap
    assert cp["NST"] == nst
    assert cp["So_cau_hinh"] == 27

    assert cp["Muc_top"] == cac_muc

    assert cp["Cau_hinh_LD"] == [
        list(c) for c in cac_cau_hinh
    ]

    assert cp["Loc_lai_MAC_local"] is False

    assert (
        cp["Ap_dung_bo_loc_chinh_thuc"] is False
    )

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:
        kiem_tra_hash(cp[nhom])

    lay_hash(file_cp)

    tap_mau = cac_nhom_mau[(fold, cap)]

    assert cp["So_ca_the"] == len(tap_mau)

    file_keep = thu_muc_to_hop / "train.keep"

    kiem_tra_file(
        file_keep,
        cp["SHA256_dau_ra"]
    )

    keep = pd.read_csv(
        file_keep,
        sep=r"\s+",
        dtype=str
    )

    assert keep["IID"].is_unique
    assert set(keep["IID"]) == tap_mau
    assert (keep["#FID"] == keep["IID"]).all()

    file_uv = (
        thu_muc_uv
        / f"fold{fold}/{cap}/chr{nst}.csv"
    )

    kiem_tra_file(
        file_uv,
        cp_ung_vien[fold]["SHA256_dau_ra"]
    )

    kiem_tra_file(
        file_uv,
        cp["SHA256_nguon"]
    )

    file_snp = (
        thu_muc_to_hop / "danh_sach_snp_giu.csv"
    )

    file_thong_ke = (
        thu_muc_to_hop / "thong_ke.csv"
    )

    for file in [file_snp, file_thong_ke]:
        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    uv = pd.read_csv(
        file_uv,
        float_precision="round_trip"
    )

    df = pd.read_csv(
        file_snp,
        float_precision="round_trip"
    )

    thong_ke = pd.read_csv(
        file_thong_ke,
        dtype={"Cap": str}
    )

    assert len(thong_ke) == 27
    assert len(df) == len(uv)
    assert len(df) == cp["So_SNP_union_top1"]

    assert df["VariantID"].is_unique
    assert uv["VariantID"].is_unique

    assert set(df["VariantID"]) == set(
        uv["VariantID"]
    )

    assert (df["NST"] == nst).all()

    # Kiểm tra dữ liệu ứng viên không bị thay đổi
    uv = uv.set_index("VariantID").loc[
        df["VariantID"]
    ].reset_index()

    for cot in uv.columns:

        assert np.array_equal(
            df[cot].to_numpy(),
            uv[cot].to_numpy()
        ), (fold, cap, nst, cot)

    vi_tri = df["POS"].to_numpy(
        dtype=np.int64
    )

    assert (np.diff(vi_tri) > 0).all()

    mac = df["MAC"].to_numpy(
        dtype=np.int64
    )

    assert (mac > 0).all()
    assert (mac <= len(tap_mau)).all()

    mac_thap = mac < 5

    assert int(mac_thap.sum()) == (
        cp["So_SNP_MAC_1_4"]
    )

    if cap in ["5", "26"]:
        assert not mac_thap.any()

    muc_top = df[[
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]].to_numpy(dtype=np.int64)

    assert np.isin(
        muc_top, [0, 1, 5, 10]
    ).all()

    assert (muc_top > 0).any(axis=1).all()

    assert (thong_ke["Fold"] == fold).all()
    assert (thong_ke["Cap"] == cap).all()
    assert (thong_ke["NST"] == nst).all()

    bang = thong_ke.set_index([
        "Top_pct",
        "Phuong_phap",
        "Cua_so_kb",
        "Nguong_r2"
    ])

    assert bang.index.is_unique

    for muc in cac_muc:

        top = (
            (muc_top > 0)
            & (muc_top <= muc)
        )

        union = top.any(axis=1)

        for i, pp in enumerate(phuong_phap):

            top_rieng = top[:, i]

            for cua_so, nguong in cac_cau_hinh:

                ten = (
                    f"Giu_top{muc}_{pp}_"
                    f"{cua_so}kb_r2_{nguong}"
                )

                giu = doc_bool(df, ten)

                assert not (
                    giu & ~union
                ).any()

                giu_top = giu & top_rieng

                dong = bang.loc[
                    (muc / 10, pp, cua_so, nguong)
                ]

                dem = {
                    "So_SNP_union": int(union.sum()),
                    "So_SNP_top_rieng": int(top_rieng.sum()),
                    "Giu_union": int(giu.sum()),
                    "Giu_top_rieng": int(giu_top.sum()),
                    "Bo_sung_ngoai_top": int(
                        (giu & ~top_rieng).sum()
                    ),
                    "MAC_1_4_ban_dau": int(
                        (union & mac_thap).sum()
                    ),
                    "Giu_MAC_1_4": int(
                        (giu & mac_thap).sum()
                    ),
                    "Giu_top_MAC_1_4": int(
                        (giu_top & mac_thap).sum()
                    )
                }

                for cot, gia_tri in dem.items():
                    assert dong[cot] == gia_tri, (
                        fold, cap, nst, cot
                    )

                assert dong["So_cap_tinh"] >= 0

                assert (
                    not union.any() or giu.any()
                )

                assert (
                    not top_rieng.any()
                    or giu_top.any()
                )

    so_khop = cp["So_cau_hinh_khop_pilot"]

    if fold == 1 and nst == 22:
        if cap not in ["5", "26"]:
            assert so_khop == 9
        else:
            assert so_khop == 0
    else:
        assert so_khop == 0

    ket_qua_mac.append({
        "Fold": fold,
        "Cap": cap,
        "NST": nst,
        "So_SNP": len(df),
        "MAC_0": int((mac == 0).sum()),
        "MAC_1_4": int(mac_thap.sum()),
        "MAC_ge_5": int((mac >= 5).sum()),
        "So_cau_hinh": len(thong_ke),
        "So_khop_pilot": so_khop
    })

    ket_qua_nst.extend(
        thong_ke.to_dict("records")
    )

    return df


# Jaccard giữa các fold
def tinh_jaccard_nst(cap, cac_df):

    # Căn chỉnh VariantID giữa 5 fold
    ids = pd.Index(
        pd.unique(
            pd.concat([
                df["VariantID"]
                for df in cac_df.values()
            ], ignore_index=True)
        )
    )

    n = len(ids)

    cac_chi_so = {
        fold: ids.get_indexer(
            df["VariantID"]
        )
        for fold, df in cac_df.items()
    }

    for chi_so in cac_chi_so.values():
        assert (chi_so >= 0).all()

    def anh_xa(fold, mask):

        ket_qua = np.zeros(
            n, dtype=bool
        )

        ket_qua[
            cac_chi_so[fold]
        ] = mask

        return ket_qua

    for muc in cac_muc:

        for pp in phuong_phap:

            for cua_so, nguong in cac_cau_hinh:

                for chien_luoc in cac_chien_luoc:

                    truoc = {}
                    sau = {}

                    ten = (
                        f"Giu_top{muc}_{pp}_"
                        f"{cua_so}kb_r2_{nguong}"
                    )

                    for fold, df in cac_df.items():

                        muc_top = df[[
                            f"Muc_top_{p}"
                            for p in phuong_phap
                        ]].to_numpy()

                        top = (
                            (muc_top > 0)
                            & (muc_top <= muc)
                        )

                        giu = doc_bool(df, ten)

                        if chien_luoc == "Union":
                            ban_dau = top.any(axis=1)
                        else:
                            i = phuong_phap.index(pp)
                            ban_dau = top[:, i]

                            giu = giu & ban_dau

                        truoc[fold] = anh_xa(
                            fold, ban_dau
                        )

                        sau[fold] = anh_xa(
                            fold, giu
                        )

                    for a, b in cac_cap_fold:

                        khoa = (
                            cap,
                            muc / 10,
                            pp,
                            cua_so,
                            nguong,
                            chien_luoc,
                            a, b
                        )

                        dem_jaccard[khoa] += [
                            np.count_nonzero(
                                truoc[a] & truoc[b]
                            ),
                            np.count_nonzero(
                                truoc[a] | truoc[b]
                            ),
                            np.count_nonzero(
                                sau[a] & sau[b]
                            ),
                            np.count_nonzero(
                                sau[a] | sau[b]
                            )
                        ]


# Xử lý từng cấp và từng NST
for cap in cac_cap:

    for nst in cac_nst:

        cac_df = {
            fold: doc_ket_qua(
                fold, cap, nst
            )
            for fold in cac_fold
        }

        tinh_jaccard_nst(
            cap, cac_df
        )

        del cac_df

    print(
        f"{cap}: 110 tổ hợp đã kiểm chứng",
        flush=True
    )


# Tổng hợp Local MAC
df_mac = pd.DataFrame(ket_qua_mac)

assert len(df_mac) == 770

assert df_mac["So_cau_hinh"].sum() == 20790
assert df_mac["So_khop_pilot"].sum() == 45

assert (
    df_mac["So_SNP"]
    == df_mac["MAC_0"]
    + df_mac["MAC_1_4"]
    + df_mac["MAC_ge_5"]
).all()

df_mac_fold = df_mac.groupby(
    ["Fold", "Cap"],
    as_index=False
).sum(numeric_only=True)

df_mac_fold = df_mac_fold.drop(
    columns="NST"
)

assert len(df_mac_fold) == 35


# Tổng hợp số SNP sau pruning
df_nst = pd.DataFrame(ket_qua_nst)

assert len(df_nst) == 20790

cot_nhom = [
    "Fold",
    "Cap",
    "Top_pct",
    "Phuong_phap",
    "Cua_so_kb",
    "Nguong_r2"
]

cot_dem = [
    "So_SNP_union",
    "So_SNP_top_rieng",
    "Giu_union",
    "Giu_top_rieng",
    "Bo_sung_ngoai_top",
    "MAC_1_4_ban_dau",
    "Giu_MAC_1_4",
    "Giu_top_MAC_1_4",
    "So_cap_tinh"
]

df_fold = df_nst.groupby(
    cot_nhom,
    as_index=False
)[cot_dem].sum()

assert len(df_fold) == 945

df_fold["Giam_union_pct"] = (
    100 * (
        1 - df_fold["Giu_union"]
        / df_fold["So_SNP_union"]
    )
)

df_fold["Giam_top_pct"] = (
    100 * (
        1 - df_fold["Giu_top_rieng"]
        / df_fold["So_SNP_top_rieng"]
    )
)

# Đối chiếu số ứng viên trước pruning
for dong in df_fold.itertuples(index=False):

    bang = bang_ung_vien[dong.Fold]

    uv = bang.loc[
        (bang["Cap"] == dong.Cap)
        & (bang["Top_pct"] == dong.Top_pct)
    ]

    assert len(uv) == 1

    uv = uv.iloc[0]

    assert dong.So_SNP_union == uv["Union"]

    assert (
        dong.So_SNP_top_rieng
        == uv[dong.Phuong_phap]
    )


# Jaccard toàn genome
ket_qua_jaccard = []

for khoa, dem in dem_jaccard.items():

    cap, muc, pp, cua_so, nguong, cl, a, b = khoa

    giao_truoc, hop_truoc, giao_sau, hop_sau = (
        map(int, dem)
    )

    assert 0 <= giao_truoc <= hop_truoc
    assert 0 <= giao_sau <= hop_sau
    assert giao_sau <= giao_truoc
    assert hop_sau <= hop_truoc

    j_truoc = (
        giao_truoc / hop_truoc
        if hop_truoc else np.nan
    )

    j_sau = (
        giao_sau / hop_sau
        if hop_sau else np.nan
    )

    ket_qua_jaccard.append({
        "Cap": cap,
        "Top_pct": muc,
        "Phuong_phap": pp,
        "Cua_so_kb": cua_so,
        "Nguong_r2": nguong,
        "Chien_luoc": cl,
        "Fold_A": a,
        "Fold_B": b,
        "Giao_truoc": giao_truoc,
        "Hop_truoc": hop_truoc,
        "Giao_sau": giao_sau,
        "Hop_sau": hop_sau,
        "Jaccard_truoc": j_truoc,
        "Jaccard_sau": j_sau
    })

df_jaccard = pd.DataFrame(
    ket_qua_jaccard
)

assert len(df_jaccard) == 3780

# Kiểm tra số SNP qua công thức tập hợp
bang_fold = df_fold.set_index(cot_nhom)

for dong in df_jaccard.itertuples(index=False):

    a = bang_fold.loc[(
        dong.Fold_A,
        dong.Cap,
        dong.Top_pct,
        dong.Phuong_phap,
        dong.Cua_so_kb,
        dong.Nguong_r2
    )]

    b = bang_fold.loc[(
        dong.Fold_B,
        dong.Cap,
        dong.Top_pct,
        dong.Phuong_phap,
        dong.Cua_so_kb,
        dong.Nguong_r2
    )]

    if dong.Chien_luoc == "Union":
        cot_truoc = "So_SNP_union"
        cot_sau = "Giu_union"
    else:
        cot_truoc = "So_SNP_top_rieng"
        cot_sau = "Giu_top_rieng"

    assert (
        dong.Giao_truoc + dong.Hop_truoc
        == a[cot_truoc] + b[cot_truoc]
    )

    assert (
        dong.Giao_sau + dong.Hop_sau
        == a[cot_sau] + b[cot_sau]
    )


# Thống kê độ ổn định của từng cấu hình
cot_nhom_j = [
    "Cap",
    "Top_pct",
    "Phuong_phap",
    "Cua_so_kb",
    "Nguong_r2",
    "Chien_luoc"
]

df_do_on_dinh = df_jaccard.groupby(
    cot_nhom_j,
    as_index=False
).agg(
    So_cap_fold=("Fold_A", "size"),
    Jaccard_truoc_mean=("Jaccard_truoc", "mean"),
    Jaccard_sau_mean=("Jaccard_sau", "mean"),
    Jaccard_sau_min=("Jaccard_sau", "min"),
    Jaccard_sau_max=("Jaccard_sau", "max")
)

assert len(df_do_on_dinh) == 378

assert (
    df_do_on_dinh["So_cap_fold"] == 10
).all()

df_do_on_dinh["Delta_Jaccard"] = (
    df_do_on_dinh["Jaccard_sau_mean"]
    - df_do_on_dinh["Jaccard_truoc_mean"]
)


# Tổng hợp số SNP theo từng chiến lược
cac_bang = []

for chien_luoc in cac_chien_luoc:

    if chien_luoc == "Union":
        cot_truoc = "So_SNP_union"
        cot_sau = "Giu_union"
        cot_giam = "Giam_union_pct"
    else:
        cot_truoc = "So_SNP_top_rieng"
        cot_sau = "Giu_top_rieng"
        cot_giam = "Giam_top_pct"

    bang = df_fold[
        cot_nhom + [
            cot_truoc,
            cot_sau,
            cot_giam
        ]
    ].copy()

    bang = bang.rename(columns={
        cot_truoc: "So_SNP_ban_dau",
        cot_sau: "So_SNP_giu",
        cot_giam: "Giam_pct"
    })

    bang["Chien_luoc"] = chien_luoc

    cac_bang.append(bang)

df_panel = pd.concat(
    cac_bang,
    ignore_index=True
)

assert len(df_panel) == 1890

df_tong_hop = df_panel.groupby(
    cot_nhom_j,
    as_index=False
).agg(
    So_fold=("Fold", "size"),
    SNP_ban_dau_mean=("So_SNP_ban_dau", "mean"),
    SNP_giu_mean=("So_SNP_giu", "mean"),
    SNP_giu_min=("So_SNP_giu", "min"),
    SNP_giu_max=("So_SNP_giu", "max"),
    SNP_giu_std=("So_SNP_giu", "std"),
    Giam_pct_mean=("Giam_pct", "mean")
)

assert len(df_tong_hop) == 378

assert (
    df_tong_hop["So_fold"] == 5
).all()

df_tong_hop = df_tong_hop.merge(
    df_do_on_dinh,
    on=cot_nhom_j,
    validate="one_to_one"
)


# Lưu kết quả
luu_csv(
    df_mac_fold,
    "mac_theo_fold.csv"
)

luu_csv(
    df_fold,
    "ld_theo_fold.csv"
)

luu_csv(
    df_panel,
    "cau_hinh_panel_theo_fold.csv"
)

luu_csv(
    df_jaccard,
    "jaccard_giua_fold.csv"
)

luu_csv(
    df_tong_hop,
    "tong_hop_cau_hinh_ld.csv"
)

ghi_json(
    file_cp_tong_hop,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "So_fold": 5,
        "So_NST": 22,
        "So_cap_phan_loai": 7,
        "So_to_hop": len(df_mac),
        "So_luot_greedy": len(df_nst),
        "So_khop_pilot_local": int(
            df_mac["So_khop_pilot"].sum()
        ),
        "So_cau_hinh_panel": len(df_panel),
        "So_cau_hinh_moi_fold": 378,
        "So_so_sanh_jaccard": len(df_jaccard),
        "Tong_luot_SNP_ung_vien": int(
            df_mac["So_SNP"].sum()
        ),
        "Tong_luot_MAC_0": int(
            df_mac["MAC_0"].sum()
        ),
        "Tong_luot_MAC_1_4": int(
            df_mac["MAC_1_4"].sum()
        ),
        "Loc_lai_MAC_local": False,
        "Dung_giao_fold_de_loc": False,
        "Co_dinh_nguong_LD": False,
        "Co_dinh_kich_thuoc_panel": False,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("\nSố tổ hợp:", len(df_mac))
print("Số lượt Greedy:", len(df_nst))
print("Số cấu hình panel:", len(df_panel))
print("Số so sánh Jaccard:", len(df_jaccard))

print(
    "Tổng lượt SNP ứng viên:",
    df_mac["So_SNP"].sum()
)

print(
    "Tổng lượt MAC 0:",
    df_mac["MAC_0"].sum()
)

print(
    "Tổng lượt MAC 1-4:",
    df_mac["MAC_1_4"].sum()
)

print("\nUnion Top 1% - In")

khao_sat = df_tong_hop.loc[
    (df_tong_hop["Top_pct"] == 1.0)
    & (df_tong_hop["Phuong_phap"] == "In")
    & (df_tong_hop["Chien_luoc"] == "Union")
]

print(
    khao_sat[[
        "Cap",
        "Cua_so_kb",
        "Nguong_r2",
        "SNP_giu_mean",
        "Giam_pct_mean",
        "Jaccard_truoc_mean",
        "Jaccard_sau_mean"
    ]].round(4).to_string(index=False)
)
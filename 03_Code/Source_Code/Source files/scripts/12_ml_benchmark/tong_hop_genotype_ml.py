"""
Kiểm toán genotype phục vụ ML Benchmark.

1. Số tổ hợp AIM:

    N = 5 fold * 7 cap = 35

2. Số panel AIM:

    N_AIM = 35 * 3 = 105

3. Số panel tham chiếu theo Fold-Cap:

    N_ref = 5 * 7 * 3 = 105

4. Tổng số bộ dữ liệu huấn luyện:

    N_data = N_AIM + N_ref = 210

5. Tỷ lệ tiết kiệm lưu trữ:

    R = (1 - N_union / N_sum) * 100

    N_union: Số SNP không trùng giữa GST, In, MI.
    N_sum: Tổng số SNP của ba phương pháp.

6. Kiểm tra toàn vẹn:

    SHA256_thuc_te = SHA256_checkpoint

Đối chiếu genotype, danh sách mẫu, thứ hạng SNP
và kết quả LD pruning đã khóa ở Phần 7.

Không lọc thêm SNP.
Không cố định kích thước panel.
Không impute, scaling hoặc huấn luyện ML.
Không sử dụng genotype Test.
"""

from pathlib import Path
from itertools import product
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]
        / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

aim = goc / "data/processed/aim_selection"
genotype = goc / "data/processed/genotypes"

thu_muc_aim = genotype / "aim_benchmark_full"
thu_muc = thu_muc_aim / "tong_hop"

cac_fold = range(1, 6)

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

phuong_phap = ["GST", "In", "MI"]

panel_tham_chieu = {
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

hash_nguon = {}


def lay_hash(file):

    ten = file.relative_to(goc).as_posix()

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    return hash_nguon[ten]


def kiem_tra_hash(ds_hash):

    for ten, ma_bam in ds_hash.items():

        assert lay_hash(goc / ten) == ma_bam, ten


def kiem_tra_file(file, ds_hash):

    ten = file.relative_to(goc).as_posix()

    assert ten in ds_hash, ten

    assert lay_hash(file) == ds_hash[ten], ten


def doc_checkpoint(file):

    cp = doc_json(file)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:

        kiem_tra_hash(cp[nhom])

    lay_hash(file)

    return cp


# Kiểm tra đủ 35 tổ hợp
cac_thieu = []

for fold, cap in product(cac_fold, cac_cap):

    file = (
        thu_muc_aim
        / f"fold{fold}/{cap}/checkpoint.json"
    )

    if not file.is_file():

        cac_thieu.append(
            f"Fold {fold} - Cap {cap}"
        )

if cac_thieu:

    raise SystemExit(
        "Thiếu checkpoint:\n"
        + "\n".join(cac_thieu)
    )

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = thu_muc / "checkpoint.json"

if file_checkpoint.exists():

    raise SystemExit(
        "Checkpoint tổng hợp đã tồn tại."
    )


# Kiểm tra khóa AIM Selection
file_khoa = aim / "khoa_aim_selection.json"

assert lay_hash(file_khoa) == (
    "332bc3c67d365be826a621e59897c93267"
    "abdde52eda803f3c803de12ee8471f"
)

khoa = doc_json(file_khoa)

assert khoa["Trang_thai"] == "DA_KHOA_KET_QUA"
assert khoa["So_cau_hinh_panel"] == 1890

assert khoa["Co_dinh_kich_thuoc_panel"] is False


# Đọc tập mẫu
file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"
file_cv = splits / "cv_folds.csv"

for file in [
    file_train,
    file_test,
    file_cv
]:

    kiem_tra_file(
        file,
        khoa["SHA256_nguon"]
    )

train = file_train.read_text(
    encoding="utf-8"
).splitlines()

test = file_test.read_text(
    encoding="utf-8"
).splitlines()

assert len(train) == len(set(train)) == 2561
assert len(test) == len(set(test)) == 641

assert not (set(train) & set(test))

cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique
assert set(cv["SampleID"]) == set(train)

cv = cv.set_index("SampleID").loc[train]

assert (
    cv.groupby("FamilyGroupFinal")[
        "CV_Fold"
    ].nunique() == 1
).all()


# Kiểm tra các panel tham chiếu
file_cp_ref = (
    genotype
    / "checkpoint_dosage_panel_train.json"
)

cp_ref = doc_checkpoint(file_cp_ref)

assert cp_ref["So_ca_the"] == 2561
assert cp_ref["So_SNP"] == 170
assert cp_ref["So_o_missing"] == 10

assert cp_ref["Da_impute"] is False
assert cp_ref["Da_scaling"] is False
assert cp_ref["Trich_xuat_test"] is False

du_lieu_ref = {}

for panel, n_snp in panel_tham_chieu.items():

    file = (
        genotype
        / f"dosage_train_{panel}.csv"
    )

    kiem_tra_file(
        file,
        cp_ref["SHA256_dau_ra"]
    )

    df = pd.read_csv(file)

    assert df.shape == (2561, n_snp + 1)

    assert df["SampleID"].tolist() == train

    assert df.columns[1:].tolist() == (
        cp_ref["Danh_sach_SNP_panel"][panel]
    )

    X = df.iloc[:, 1:].to_numpy(
        dtype=np.float64
    )

    assert (
        np.isnan(X)
        | np.isin(X, [0, 1, 2])
    ).all()

    n_thieu = int(np.isnan(X).sum())

    assert n_thieu == (
        10 if panel == "Seldin128" else 0
    )

    du_lieu_ref[panel] = X


# Báo cáo dữ liệu
bao_cao_aim = []
bao_cao_ml = []

for fold, cap in product(cac_fold, cac_cap):

    folder = (
        thu_muc_aim / f"fold{fold}/{cap}"
    )

    file_cp = folder / "checkpoint.json"

    cp = doc_checkpoint(file_cp)

    assert cp["Fold"] == fold
    assert cp["Cap"] == cap

    assert cp["So_ca_the"] == 2561

    assert cp["Top_pct"] == 1.0
    assert cp["Cua_so_kb"] == 500
    assert cp["Nguong_r2"] == 0.5
    assert cp["Chien_luoc"] == "Union"

    assert cp["Giu_toan_bo_SNP_sau_pruning"] is True
    assert cp["Co_dinh_kich_thuoc_panel"] is False

    assert cp["So_missing"] == 0
    assert cp["Da_impute"] is False
    assert cp["Da_scaling"] is False
    assert cp["Trich_xuat_test"] is False


    # Kiểm tra ma trận và danh sách SNP
    file_X = folder / "genotype_aim.npy"

    file_snp = folder / "danh_sach_snp.csv"

    file_mau = folder / "danh_sach_mau.csv"

    file_panel = folder / "ke_hoach_panel.csv"

    for file in [
        file_X,
        file_snp,
        file_mau,
        file_panel
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    X = np.load(
        file_X,
        mmap_mode="r",
        allow_pickle=False
    )

    snp = pd.read_csv(file_snp)

    mau = pd.read_csv(file_mau)

    panel = pd.read_csv(
        file_panel,
        dtype={"Cap": str},
        float_precision="round_trip"
    )

    n_union = len(snp)

    assert n_union == cp["So_SNP_khong_trung"]

    assert X.shape == (2561, n_union)

    assert X.dtype == np.uint8

    # uint8 không thể có giá trị âm
    assert X.max() <= 2

    assert mau["SampleID"].tolist() == train

    assert snp["VariantID"].is_unique

    assert np.array_equal(
        snp["Cot_genotype"].to_numpy(),
        np.arange(n_union)
    )

    assert set(panel["VariantID"]) == (
        set(snp["VariantID"])
    )

    assert set(panel["Phuong_phap"]) == (
        set(phuong_phap)
    )

    assert (panel["Fold"] == fold).all()
    assert (panel["Cap"] == cap).all()

    assert (panel["Diem"] > 0).all()
    assert (panel["MAC"] >= 5).all()

    assert not panel.duplicated([
        "Phuong_phap", "VariantID"
    ]).any()

    cot = panel["Cot_genotype"].to_numpy(
        dtype=np.int64
    )

    assert ((cot >= 0) & (cot < n_union)).all()

    assert np.array_equal(
        snp.iloc[cot]["VariantID"].to_numpy(),
        panel["VariantID"].to_numpy()
    )


    # Xác định mẫu Training và Validation
    mask_cap = np.ones(
        len(train),
        dtype=bool
    )

    if cap not in ["5", "26"]:

        mask_cap = (
            cv["Superpopulation"].to_numpy()
            == cap
        )

    mask_train = (
        mask_cap
        & (cv["CV_Fold"].to_numpy() != fold)
    )

    mask_val = (
        mask_cap
        & (cv["CV_Fold"].to_numpy() == fold)
    )

    n_train = int(mask_train.sum())
    n_val = int(mask_val.sum())

    assert n_train > 0
    assert n_val > 0

    assert not (mask_train & mask_val).any()

    assert np.array_equal(
        mask_train | mask_val,
        mask_cap
    )

    assert n_train == cp["So_ca_the_tinh_MAC"]

    cot_nhan = (
        "Superpopulation"
        if cap == "5"
        else "Population"
    )

    y = cv[cot_nhan].to_numpy()

    lop_train = set(y[mask_train])
    lop_val = set(y[mask_val])

    assert lop_train == lop_val

    assert len(lop_train) == (
        so_lop_theo_cap[cap]
    )

    gia_dinh = cv[
        "FamilyGroupFinal"
    ].to_numpy()

    assert not (
        set(gia_dinh[mask_train])
        & set(gia_dinh[mask_val])
    )


    # Đối chiếu thứ hạng ở Phần 7
    folder_rank = (
        aim / f"panel_ung_vien/fold{fold}/{cap}"
    )

    file_rank_cp = folder_rank / "checkpoint.json"

    kiem_tra_file(
        file_rank_cp,
        khoa["SHA256_nguon"]
    )

    rank_cp = doc_json(file_rank_cp)

    file_rank_snp = (
        folder_rank / "danh_sach_ung_vien.csv"
    )

    file_rank = (
        folder_rank / "thu_hang_panel.npy"
    )

    file_cau_hinh = (
        folder_rank / "cau_hinh_panel.csv"
    )

    for file in [
        file_rank_snp,
        file_rank,
        file_cau_hinh
    ]:

        kiem_tra_file(
            file,
            rank_cp["SHA256_dau_ra"]
        )

        kiem_tra_file(
            file,
            khoa["SHA256_nguon"]
        )

    rank_snp = pd.read_csv(
        file_rank_snp,
        usecols=["VariantID"]
    )

    rank = np.load(
        file_rank,
        mmap_mode="r",
        allow_pickle=False
    )

    cau_hinh = pd.read_csv(
        file_cau_hinh,
        dtype={"Cap": str}
    )

    assert rank.shape == (
        27, len(rank_snp)
    )

    so_snp_pp = {}

    for pp in phuong_phap:

        dong = cau_hinh.loc[
            (cau_hinh["Phuong_phap"] == pp)
            & (cau_hinh["Top_pct"] == 1.0)
            & (cau_hinh["Cua_so_kb"] == 500)
            & (cau_hinh["Nguong_r2"] == 0.5)
            & (cau_hinh["Chien_luoc"] == "Union")
        ]

        assert len(dong) == 1

        dong = dong.iloc[0]

        hang = rank[int(dong["Dong_mang"])]

        chi_so = np.flatnonzero(hang > 0)

        chi_so = chi_so[
            np.argsort(hang[chi_so])
        ]

        nhom = panel.loc[
            panel["Phuong_phap"] == pp
        ].sort_values("Hang")

        n = len(nhom)

        assert n == len(chi_so)
        assert n == dong["So_SNP_giu"]

        assert n == cp[
            "So_SNP_theo_phuong_phap"
        ][pp]

        assert np.array_equal(
            nhom["Hang"].to_numpy(),
            np.arange(1, n + 1)
        )

        assert np.array_equal(
            nhom["VariantID"].to_numpy(),
            rank_snp.iloc[chi_so][
                "VariantID"
            ].to_numpy()
        )

        so_snp_pp[pp] = n

        bao_cao_ml.append({
            "Fold": fold,
            "Cap": cap,
            "Loai_panel": "AIM",
            "Panel": pp,
            "So_lop": len(lop_train),
            "So_train": n_train,
            "So_validation": n_val,
            "So_SNP": n,
            "Missing_train": 0,
            "Missing_validation": 0
        })

    tong_snp = sum(so_snp_pp.values())

    assert tong_snp == len(panel)

    assert tong_snp == (
        cp["So_kiem_tra_MAC_khop"]
    )

    bao_cao_aim.append({
        "Fold": fold,
        "Cap": cap,
        "GST": so_snp_pp["GST"],
        "In": so_snp_pp["In"],
        "MI": so_snp_pp["MI"],
        "So_SNP_khong_trung": n_union,
        "Tong_luot_SNP": tong_snp,
        "So_MAC_khop": tong_snp,
        "So_missing": 0,
        "Tiet_kiem_pct": (
            100 * (1 - n_union / tong_snp)
        ),
        "Dung_luong_byte": (
            file_X.stat().st_size
        )
    })


    # Thông tin ba panel tham chiếu
    for ten, X_ref in du_lieu_ref.items():

        bao_cao_ml.append({
            "Fold": fold,
            "Cap": cap,
            "Loai_panel": "Tham_chieu",
            "Panel": ten,
            "So_lop": len(lop_train),
            "So_train": n_train,
            "So_validation": n_val,
            "So_SNP": X_ref.shape[1],
            "Missing_train": int(
                np.isnan(X_ref[mask_train]).sum()
            ),
            "Missing_validation": int(
                np.isnan(X_ref[mask_val]).sum()
            )
        })

    del X
    del hang
    del rank

    print(
        f"Fold {fold} - Cap {cap}: OK"
    )


# Tổng hợp kết quả
df_aim = pd.DataFrame(bao_cao_aim)

df_ml = pd.DataFrame(bao_cao_ml)

assert len(df_aim) == 35

assert len(df_ml) == 210

assert (
    df_ml["Loai_panel"] == "AIM"
).sum() == 105

assert (
    df_ml["Loai_panel"] == "Tham_chieu"
).sum() == 105

assert not df_ml.duplicated([
    "Fold", "Cap", "Loai_panel", "Panel"
]).any()

assert (
    df_ml.groupby(["Fold", "Cap"]).size()
    == 6
).all()

df_tong_hop = df_aim.groupby(
    "Cap",
    sort=False
).agg(
    So_fold=("Fold", "size"),
    GST_mean=("GST", "mean"),
    In_mean=("In", "mean"),
    MI_mean=("MI", "mean"),
    SNP_union_mean=(
        "So_SNP_khong_trung", "mean"
    ),
    SNP_union_min=(
        "So_SNP_khong_trung", "min"
    ),
    SNP_union_max=(
        "So_SNP_khong_trung", "max"
    ),
    Tong_MAC_khop=("So_MAC_khop", "sum"),
    Dung_luong_byte=(
        "Dung_luong_byte", "sum"
    )
).reset_index()

assert len(df_tong_hop) == 7

assert (df_tong_hop["So_fold"] == 5).all()


# Lưu báo cáo
file_bao_cao_aim = (
    thu_muc / "genotype_aim_theo_fold.csv"
)

file_tong_hop = (
    thu_muc / "tong_hop_genotype_aim.csv"
)

file_ke_hoach = (
    thu_muc / "ke_hoach_du_lieu_ml.csv"
)

df_aim.to_csv(
    file_bao_cao_aim,
    index=False
)

df_tong_hop.to_csv(
    file_tong_hop,
    index=False
)

df_ml.to_csv(
    file_ke_hoach,
    index=False
)

tong_byte = int(
    df_aim["Dung_luong_byte"].sum()
)

tong_mac = int(
    df_aim["So_MAC_khop"].sum()
)

tong_union = int(
    df_aim["So_SNP_khong_trung"].sum()
)


# Checkpoint
ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_AIM": 35,
        "So_panel_AIM": 105,
        "So_panel_tham_chieu_theo_fold_cap": 105,
        "So_bo_du_lieu_ML": 210,
        "So_ca_the_phat_trien": 2561,
        "So_ca_the_test": 641,
        "Tong_luot_SNP_AIM_khong_trung": tong_union,
        "Tong_luot_MAC_khop": tong_mac,
        "Tong_missing_AIM": 0,
        "Dung_luong_genotype_AIM_byte": tong_byte,
        "Co_dinh_kich_thuoc_panel": False,
        "Giu_toan_bo_SNP_sau_pruning": True,
        "Da_impute": False,
        "Da_scaling": False,
        "Da_huan_luyen_ML": False,
        "Trich_xuat_test": False,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_bao_cao_aim,
            file_tong_hop,
            file_ke_hoach
        ])
    }
)

print("\nSố tổ hợp AIM:", len(df_aim))

print("Số panel AIM:", 105)

print("Số bộ dữ liệu ML:", len(df_ml))

print("Tổng lượt MAC khớp:", tong_mac)

print("Tổng missing AIM:", 0)

print(
    "Dung lượng genotype AIM GiB:",
    round(tong_byte / 1024**3, 4)
)

print(
    "\n",
    df_tong_hop.drop(
        columns=["Dung_luong_byte"]
    ).round(2).to_string(index=False)
)
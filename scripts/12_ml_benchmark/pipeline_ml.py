"""
Các hàm dùng chung cho ML Benchmark.

1. Chia dữ liệu:

    X_train = X[CV_Fold != fold]
    X_val   = X[CV_Fold == fold]

    Với Local, chỉ lấy mẫu thuộc
    Superpopulation tương ứng.

2. Mode Imputation:

    m_j = argmax_g count(X_train_ij = g)

    g thuộc {0, 1, 2}.
    j: SNP.
    i: Cá thể.

    Nếu missing tại SNP j:
        X_ij = m_j

    Chỉ tính Mode từ Training.
    Nếu đồng hạng, chọn genotype nhỏ nhất.

3. Label Encoding:

    y thuộc {0, 1, ..., C - 1}

    C: Số lớp phân loại.
    Ánh xạ nhãn được xác định từ Training.

4. Metrics:

    Accuracy = N_correct / N_total

    Precision_c = TP_c / (TP_c + FP_c)

    Recall_c = TP_c / (TP_c + FN_c)

    F1_c = 2 * Precision_c * Recall_c
           / (Precision_c + Recall_c)

    Macro_F1 = sum(F1_c) / C

    Balanced_Accuracy = sum(Recall_c) / C

Giữ toàn bộ SNP đã chọn ở Phần 7.
Không cố định kích thước panel.
Không scaling trong benchmark ban đầu.
Không sử dụng genotype Test.
"""

from pathlib import Path
from functools import lru_cache
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]
        / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, tinh_sha256
)

genotype = goc / "data/processed/genotypes"

aim = genotype / "aim_benchmark_full"

tong_hop = aim / "tong_hop"

file_cp = tong_hop / "checkpoint.json"

cp = doc_json(file_cp)

assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp["So_bo_du_lieu_ML"] == 210
assert cp["So_to_hop_AIM"] == 35
assert cp["Trich_xuat_test"] is False

cac_panel_ref = [
    "Gabara5", "Kidd55", "Seldin128"
]

cac_panel_aim = ["GST", "In", "MI"]

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]


# Kiểm tra SHA256, không băm lại
# cùng một file nhiều lần trong một phiên chạy
@lru_cache(maxsize=None)
def kiem_tra_file(file):

    ten = file.relative_to(goc).as_posix()

    ds_hash = cp["SHA256_nguon"]

    if ten not in ds_hash:
        ds_hash = cp["SHA256_dau_ra"]

    assert ten in ds_hash, ten

    assert tinh_sha256(file) == (
        ds_hash[ten]
    ), ten


# Đọc danh sách mẫu và kế hoạch ML
file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"
file_cv = splits / "cv_folds.csv"

file_ke_hoach = (
    tong_hop / "ke_hoach_du_lieu_ml.csv"
)

for file in [
    file_train,
    file_test,
    file_cv,
    file_ke_hoach
]:
    kiem_tra_file(file)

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

ke_hoach = pd.read_csv(
    file_ke_hoach,
    dtype={"Cap": str}
)

assert len(ke_hoach) == 210


# Xác định Training và Validation
def chia_mau(fold, cap):

    assert 1 <= fold <= 5
    assert cap in cac_cap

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

    dong_train = np.flatnonzero(mask_train)
    dong_val = np.flatnonzero(mask_val)

    assert len(dong_train) > 0
    assert len(dong_val) > 0

    assert not (mask_train & mask_val).any()

    gia_dinh = cv[
        "FamilyGroupFinal"
    ].to_numpy()

    assert not (
        set(gia_dinh[dong_train])
        & set(gia_dinh[dong_val])
    )

    return dong_train, dong_val


# Điền missing bằng Mode của Training
def dien_missing(X_train, X_val):

    cot_thieu = np.flatnonzero(
        np.isnan(X_train).any(axis=0)
        | np.isnan(X_val).any(axis=0)
    )

    gia_tri_dien = {}

    for j in cot_thieu:

        cot = X_train[:, j]

        hop_le = cot[~np.isnan(cot)]

        assert len(hop_le) > 0

        dem = np.bincount(
            hop_le.astype(np.int64),
            minlength=3
        )

        mode = int(np.argmax(dem))

        X_train[
            np.isnan(X_train[:, j]), j
        ] = mode

        X_val[
            np.isnan(X_val[:, j]), j
        ] = mode

        gia_tri_dien[int(j)] = mode

    assert not np.isnan(X_train).any()
    assert not np.isnan(X_val).any()

    return gia_tri_dien


# Đọc dữ liệu cho một thực nghiệm
def doc_du_lieu(fold, cap, panel):

    assert panel in (
        cac_panel_ref + cac_panel_aim
    )

    dong_train, dong_val = chia_mau(
        fold, cap
    )

    tt = ke_hoach.loc[
        (ke_hoach["Fold"] == fold)
        & (ke_hoach["Cap"] == cap)
        & (ke_hoach["Panel"] == panel)
    ]

    assert len(tt) == 1

    tt = tt.iloc[0]

    if panel in cac_panel_ref:

        file = (
            genotype
            / f"dosage_train_{panel}.csv"
        )

        kiem_tra_file(file)

        df = pd.read_csv(file)

        assert df["SampleID"].tolist() == train

        ds_snp = df.columns[1:].tolist()

        X = df.iloc[:, 1:].to_numpy(
            dtype=np.float32
        )

        X_train = X[dong_train].copy()
        X_val = X[dong_val].copy()

        del X

    else:

        folder = aim / f"fold{fold}/{cap}"

        file_X = folder / "genotype_aim.npy"

        file_panel = (
            folder / "ke_hoach_panel.csv"
        )

        file_mau = (
            folder / "danh_sach_mau.csv"
        )

        for file in [
            file_X, file_panel, file_mau
        ]:
            kiem_tra_file(file)

        mau = pd.read_csv(file_mau)

        assert mau["SampleID"].tolist() == train

        bang = pd.read_csv(
            file_panel,
            dtype={"Cap": str}
        )

        # Giữ toàn bộ SNP của phương pháp
        nhom = bang.loc[
            bang["Phuong_phap"] == panel
        ].sort_values("Cot_genotype")

        assert nhom["VariantID"].is_unique

        cot = nhom[
            "Cot_genotype"
        ].to_numpy(dtype=np.int64)

        ds_snp = nhom["VariantID"].tolist()

        X = np.load(
            file_X,
            mmap_mode="r",
            allow_pickle=False
        )

        assert X.dtype == np.uint8
        assert X.shape[0] == 2561

        assert (
            (cot >= 0)
            & (cot < X.shape[1])
        ).all()

        X_train = X[
            np.ix_(dong_train, cot)
        ].astype(np.float32)

        X_val = X[
            np.ix_(dong_val, cot)
        ].astype(np.float32)

        del X

    assert X_train.shape == (
        int(tt["So_train"]),
        int(tt["So_SNP"])
    )

    assert X_val.shape == (
        int(tt["So_validation"]),
        int(tt["So_SNP"])
    )

    assert len(ds_snp) == tt["So_SNP"]

    for X in [X_train, X_val]:

        assert (
            np.isnan(X)
            | (X == 0)
            | (X == 1)
            | (X == 2)
        ).all()

    missing_train = int(
        np.isnan(X_train).sum()
    )

    missing_val = int(
        np.isnan(X_val).sum()
    )

    assert missing_train == tt["Missing_train"]
    assert missing_val == tt["Missing_validation"]

    gia_tri_dien = dien_missing(
        X_train, X_val
    )

    # Mã hóa nhãn
    cot_nhan = (
        "Superpopulation"
        if cap == "5"
        else "Population"
    )

    y = cv[cot_nhan].to_numpy()

    y_train_goc = y[dong_train]
    y_val_goc = y[dong_val]

    cac_lop = sorted(set(y_train_goc))

    assert set(y_val_goc) == set(cac_lop)

    assert len(cac_lop) == tt["So_lop"]

    anh_xa = {
        lop: i
        for i, lop in enumerate(cac_lop)
    }

    y_train = np.array([
        anh_xa[lop]
        for lop in y_train_goc
    ], dtype=np.int64)

    y_val = np.array([
        anh_xa[lop]
        for lop in y_val_goc
    ], dtype=np.int64)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "Danh_sach_lop": cac_lop,
        "Danh_sach_SNP": ds_snp,
        "SampleID_train": [
            train[i] for i in dong_train
        ],
        "SampleID_val": [
            train[i] for i in dong_val
        ],
        "Missing_train": missing_train,
        "Missing_val": missing_val,
        "Gia_tri_dien": gia_tri_dien
    }


# Hàm tính các chỉ số đánh giá
def tinh_metrics(y_that, y_du_doan, so_lop):

    y_that = np.asarray(y_that)
    y_du_doan = np.asarray(y_du_doan)

    assert y_that.ndim == 1
    assert y_that.shape == y_du_doan.shape

    nhan = np.arange(so_lop)

    assert set(y_that) == set(nhan)

    assert np.isin(
        y_du_doan, nhan
    ).all()

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_that,
            y_du_doan,
            labels=nhan,
            average="macro",
            zero_division=0
        )
    )

    accuracy = accuracy_score(
        y_that, y_du_doan
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_that, y_du_doan
        )
    )

    cm = confusion_matrix(
        y_that,
        y_du_doan,
        labels=nhan
    )

    assert cm.sum() == len(y_that)

    assert np.isclose(
        balanced_accuracy, recall
    )

    ket_qua = {
        "Accuracy": float(accuracy),
        "Balanced_Accuracy": float(
            balanced_accuracy
        ),
        "Macro_Precision": float(precision),
        "Macro_Recall": float(recall),
        "Macro_F1": float(f1)
    }

    return ket_qua, cm


# Kiểm chứng các hàm
if __name__ == "__main__":

    # Kiểm tra công thức Metrics
    y_that = np.array([0, 0, 1, 1])

    y_du_doan = np.array([0, 1, 1, 1])

    metrics, cm = tinh_metrics(
        y_that, y_du_doan, 2
    )

    assert np.isclose(
        metrics["Accuracy"], 0.75
    )

    assert np.isclose(
        metrics["Macro_F1"], 11 / 15
    )

    assert np.array_equal(
        cm,
        np.array([[1, 1], [0, 2]])
    )

    # Kiểm tra Mode Imputation
    X_train = np.array([
        [0], [0], [1], [2]
    ], dtype=np.float32)

    X_val = np.array([
        [2], [np.nan], [2]
    ], dtype=np.float32)

    gia_tri = dien_missing(
        X_train, X_val
    )

    assert gia_tri == {0: 0}
    assert X_val[1, 0] == 0

    # Kiểm tra dữ liệu thực tế
    for cap, panel in [
        ("5", "Seldin128"),
        ("5", "GST"),
        ("AFR", "In")
    ]:

        du_lieu = doc_du_lieu(
            1, cap, panel
        )

        print(f"\nFold 1 - Cap {cap} - {panel}")

        print(
            "Training:",
            du_lieu["X_train"].shape
        )

        print(
            "Validation:",
            du_lieu["X_val"].shape
        )

        print(
            "Số lớp:",
            len(du_lieu["Danh_sach_lop"])
        )

        print(
            "Missing trước impute:",
            du_lieu["Missing_train"]
            + du_lieu["Missing_val"]
        )

        del du_lieu

    print("\nML Pipeline: OK")
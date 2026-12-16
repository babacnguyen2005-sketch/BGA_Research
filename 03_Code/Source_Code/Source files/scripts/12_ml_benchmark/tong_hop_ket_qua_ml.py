"""
Tổng hợp kết quả Machine Learning Benchmark.

1. Trung bình 5 fold:

    Mean = sum(F_i) / 5

2. Độ lệch chuẩn mẫu:

    SD = sqrt(sum((F_i - Mean)^2) / 4)

    F_i: Giá trị metric tại fold i.

3. Out-of-Fold predictions:

    OOF = hop Prediction_i, i = 1,...,5

    Mỗi cá thể xuất hiện đúng một lần
    trong OOF của mỗi Panel-Cap.

4. Confusion Matrix tổng hợp:

    CM_total = sum(CM_i)

5. Chênh lệch hiệu năng:

    Delta_F1 = F1_AIM - F1_Reference

6. Số tổ hợp:

    5 fold * 7 cap * 6 panel = 210

    Sau tổng hợp:
    7 cap * 6 panel = 42

Kiểm tra SHA256 và tính lại Metrics từ dự đoán.
Không huấn luyện lại mô hình.
Không thay đổi số lượng SNP.
Không sử dụng Test.
"""

from pathlib import Path
from itertools import product
import sys

import numpy as np
import pandas as pd

from pipeline_ml import (
    goc, file_cp, cv, train,
    cac_cap, cac_panel_ref,
    cac_panel_aim, ke_hoach,
    chia_mau, tinh_metrics,
    kiem_tra_file
)

from kiem_tra_maf_mac import (
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

if len(sys.argv) != 2:

    raise SystemExit(
        "Cách chạy: python tong_hop_ket_qua_ml.py <Model>"
    )

model = sys.argv[1]

assert model in ["KNN", "NB", "DT", "XGB"]

cac_panel = cac_panel_ref + cac_panel_aim

ml = goc / "data/processed/ml_benchmark"

genotype = goc / "data/processed/genotypes"

thu_muc = ml / "tong_hop" / model

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = thu_muc / "checkpoint.json"

if file_checkpoint.exists():

    raise SystemExit(
        "Checkpoint tổng hợp đã tồn tại."
    )

hash_nguon = bam_cac_file([file_cp])

cac_metrics = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]


# Kiểm tra mã băm
def lay_hash(file):

    ten = file.relative_to(goc).as_posix()

    if ten not in hash_nguon:

        hash_nguon[ten] = tinh_sha256(file)

    return hash_nguon[ten]


def kiem_tra_hash(ds):

    for ten, ma_bam in ds.items():

        assert lay_hash(goc / ten) == ma_bam, ten


# Đọc danh sách SNP gốc
def doc_snp(fold, cap, panel):

    if panel in cac_panel_ref:

        file = (
            genotype
            / f"dosage_train_{panel}.csv"
        )

        kiem_tra_file(file)

        ds_snp = pd.read_csv(
            file,
            nrows=0
        ).columns[1:].tolist()

    else:

        file = (
            genotype / "aim_benchmark_full"
            / f"fold{fold}/{cap}"
            / "ke_hoach_panel.csv"
        )

        kiem_tra_file(file)

        bang = pd.read_csv(
            file,
            dtype={"Cap": str}
        )

        ds_snp = (
            bang.loc[
                bang["Phuong_phap"] == panel
            ]
            .sort_values("Cot_genotype")
            ["VariantID"]
            .tolist()
        )

    lay_hash(file)

    return ds_snp


# Kiểm tra đủ checkpoint
for fold, cap, panel in product(
    range(1, 6),
    cac_cap,
    cac_panel
):

    file = (
        ml / model
        / f"fold{fold}/{cap}/{panel}"
        / "checkpoint.json"
    )

    assert file.is_file(), file


ket_qua = []

cac_du_doan = []

tham_so_chung = None


# Kiểm tra từng thực nghiệm
for fold, cap, panel in product(
    range(1, 6),
    cac_cap,
    cac_panel
):

    folder = (
        ml / model
        / f"fold{fold}/{cap}/{panel}"
    )

    file_cp_model = folder / "checkpoint.json"

    cp = doc_json(file_cp_model)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["Model"] == model
    assert cp["Fold"] == fold
    assert cp["Cap"] == cap
    assert cp["Panel"] == panel

    assert cp["Da_tuning"] is False
    assert cp["Su_dung_test"] is False
    assert cp["Scaling"] is False

    assert (
        cp["Feature_Selection_bo_sung"]
        is False
    )

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:

        kiem_tra_hash(cp[nhom])

    lay_hash(file_cp_model)

    if tham_so_chung is None:

        tham_so_chung = cp["Hyperparameter"]

    assert (
        cp["Hyperparameter"] == tham_so_chung
    )


    # Đối chiếu kế hoạch dữ liệu
    tt = ke_hoach.loc[
        (ke_hoach["Fold"] == fold)
        & (ke_hoach["Cap"] == cap)
        & (ke_hoach["Panel"] == panel)
    ]

    assert len(tt) == 1

    tt = tt.iloc[0]

    for cot in [
        "So_train",
        "So_validation",
        "So_SNP",
        "So_lop",
        "Missing_train",
        "Missing_validation"
    ]:

        assert cp[cot] == tt[cot], cot


    # Kiểm tra danh sách SNP
    file_snp = (
        folder / "danh_sach_snp.txt"
    )

    ds_snp = file_snp.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(ds_snp) == cp["So_SNP"]

    assert len(ds_snp) == len(set(ds_snp))

    assert ds_snp == doc_snp(
        fold, cap, panel
    )


    # Kiểm tra dự đoán Validation
    file_du_doan = (
        folder / "du_doan_validation.csv"
    )

    du_doan = pd.read_csv(file_du_doan)

    dong_train, dong_val = chia_mau(
        fold, cap
    )

    assert du_doan["SampleID"].is_unique

    assert du_doan["SampleID"].tolist() == [
        train[i] for i in dong_val
    ]

    cot_nhan = (
        "Superpopulation"
        if cap == "5"
        else "Population"
    )

    nhan_that = (
        cv.iloc[dong_val][cot_nhan]
        .to_numpy()
    )

    assert np.array_equal(
        du_doan["Nhan_that"].to_numpy(),
        nhan_that
    )

    cac_lop = sorted(
        set(cv.iloc[dong_train][cot_nhan])
    )

    assert cp["Danh_sach_lop"] == cac_lop

    anh_xa = {
        lop: i
        for i, lop in enumerate(cac_lop)
    }

    y_that = du_doan["Nhan_that"].map(
        anh_xa
    ).to_numpy()

    y_pred = du_doan["Nhan_du_doan"].map(
        anh_xa
    ).to_numpy()

    assert not pd.isna(y_pred).any()

    assert pd.api.types.is_bool_dtype(
        du_doan["Du_doan_dung"]
    )

    assert np.array_equal(
        du_doan["Du_doan_dung"].to_numpy(),
        y_that == y_pred
    )


    # Tính lại Metrics
    metrics, cm = tinh_metrics(
        y_that,
        y_pred,
        len(cac_lop)
    )

    for ten in cac_metrics:

        assert np.isclose(
            metrics[ten],
            cp[ten]
        ), (fold, cap, panel, ten)


    # Kiểm tra Confusion Matrix
    file_cm = folder / "confusion_matrix.csv"

    cm_cu = pd.read_csv(
        file_cm,
        index_col=0
    )

    assert cm_cu.index.tolist() == cac_lop

    assert cm_cu.columns.tolist() == cac_lop

    assert np.array_equal(
        cm,
        cm_cu.to_numpy()
    )


    # Kiểm tra file Metrics
    file_metrics = folder / "metrics.csv"

    bang_metrics = pd.read_csv(
        file_metrics,
        dtype={"Cap": str}
    )

    assert len(bang_metrics) == 1

    dong = bang_metrics.iloc[0]

    assert dong["Model"] == model
    assert dong["Fold"] == fold
    assert dong["Cap"] == cap
    assert dong["Panel"] == panel

    for ten in cac_metrics + [
        "So_train",
        "So_validation",
        "So_SNP",
        "So_lop",
        "Missing_train",
        "Missing_validation",
        "Thoi_gian_train_s",
        "Thoi_gian_predict_s"
    ]:

        assert np.isclose(
            dong[ten], cp[ten]
        ), ten

    assert dong["Thoi_gian_train_s"] >= 0
    assert dong["Thoi_gian_predict_s"] >= 0

    ket_qua.append(dong.to_dict())

    du_doan["Fold"] = fold
    du_doan["Cap"] = cap
    du_doan["Panel"] = panel

    cac_du_doan.append(du_doan)


# Tổng hợp kết quả từng fold
df = pd.DataFrame(ket_qua)

assert len(df) == 210

assert not df.duplicated([
    "Fold", "Cap", "Panel"
]).any()

df_oof = pd.concat(
    cac_du_doan,
    ignore_index=True
)

assert not df_oof.duplicated([
    "Cap", "Panel", "SampleID"
]).any()


# Tổng hợp 5 fold
bao_cao = []

cac_cm = []

for (cap, panel), nhom in df.groupby([
    "Cap", "Panel"
]):

    assert len(nhom) == 5

    assert sorted(
        nhom["Fold"].tolist()
    ) == list(range(1, 6))

    tt = {
        "Model": model,
        "Cap": cap,
        "Panel": panel,
        "So_fold": 5,
        "SNP_mean": nhom["So_SNP"].mean(),
        "SNP_min": int(nhom["So_SNP"].min()),
        "SNP_max": int(nhom["So_SNP"].max())
    }

    for ten in cac_metrics:

        tt[f"{ten}_mean"] = (
            nhom[ten].mean()
        )

        tt[f"{ten}_std"] = (
            nhom[ten].std(ddof=1)
        )

    for ten in [
        "Thoi_gian_train_s",
        "Thoi_gian_predict_s"
    ]:

        tt[f"{ten}_mean"] = nhom[ten].mean()

        tt[f"{ten}_std"] = (
            nhom[ten].std(ddof=1)
        )


    # Out-of-Fold predictions
    oof = df_oof.loc[
        (df_oof["Cap"] == cap)
        & (df_oof["Panel"] == panel)
    ]

    if cap in ["5", "26"]:

        tap_mau = set(train)

    else:

        tap_mau = set(
            cv.index[
                cv["Superpopulation"] == cap
            ]
        )

    assert oof["SampleID"].is_unique

    assert set(oof["SampleID"]) == tap_mau

    assert len(oof) == (
        nhom["So_validation"].sum()
    )

    cac_lop = sorted(
        oof["Nhan_that"].unique()
    )

    anh_xa = {
        lop: i
        for i, lop in enumerate(cac_lop)
    }

    y_that = oof["Nhan_that"].map(
        anh_xa
    ).to_numpy()

    y_pred = oof["Nhan_du_doan"].map(
        anh_xa
    ).to_numpy()

    metrics_oof, cm = tinh_metrics(
        y_that,
        y_pred,
        len(cac_lop)
    )

    tt["So_mau_OOF"] = len(oof)

    for ten, gia_tri in metrics_oof.items():

        tt[f"{ten}_OOF"] = gia_tri

    bao_cao.append(tt)

    for i, lop_that in enumerate(cac_lop):

        for j, lop_du_doan in enumerate(cac_lop):

            cac_cm.append({
                "Cap": cap,
                "Panel": panel,
                "Nhan_that": lop_that,
                "Nhan_du_doan": lop_du_doan,
                "So_ca_the": int(cm[i, j])
            })


df_tong_hop = pd.DataFrame(bao_cao)

df_cm = pd.DataFrame(cac_cm)

assert len(df_tong_hop) == 42

assert len(df_oof) == 46098


# So sánh Macro F1
bang_f1 = df_tong_hop.pivot(
    index="Cap",
    columns="Panel",
    values="Macro_F1_mean"
).loc[cac_cap, cac_panel]


# Chênh lệch AIM với từng panel tham chiếu
so_sanh = []

for cap, pp, ref in product(
    cac_cap,
    cac_panel_aim,
    cac_panel_ref
):

    f1_aim = bang_f1.loc[cap, pp]

    f1_ref = bang_f1.loc[cap, ref]

    so_sanh.append({
        "Cap": cap,
        "AIM": pp,
        "Tham_chieu": ref,
        "Macro_F1_AIM": f1_aim,
        "Macro_F1_Ref": f1_ref,
        "Delta_F1": f1_aim - f1_ref,
        "Delta_diem_phan_tram": (
            100 * (f1_aim - f1_ref)
        )
    })

df_so_sanh = pd.DataFrame(so_sanh)

assert len(df_so_sanh) == 63


# Lưu kết quả
cac_file_dau_ra = []


def luu_csv(bang, ten):

    file = thu_muc / ten

    bang.to_csv(
        file,
        index=False
    )

    cac_file_dau_ra.append(file)


luu_csv(
    df,
    "metrics_theo_fold.csv"
)

luu_csv(
    df_tong_hop,
    "tong_hop_5_fold.csv"
)

luu_csv(
    df_oof,
    "du_doan_OOF.csv"
)

luu_csv(
    df_cm,
    "confusion_matrix_OOF.csv"
)

luu_csv(
    bang_f1.reset_index(),
    "so_sanh_macro_f1.csv"
)

luu_csv(
    df_so_sanh,
    "so_sanh_aim_tham_chieu.csv"
)


# Checkpoint
ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Model": model,
        "So_luot_huan_luyen": 210,
        "So_to_hop_tong_hop": 42,
        "So_luot_du_doan_OOF": len(df_oof),
        "So_so_sanh_AIM_Ref": 63,
        "Metric_chinh": "Macro_F1_mean",
        "Hyperparameter": tham_so_chung,
        "Da_tuning": False,
        "Su_dung_test": False,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("Số lượt huấn luyện:", len(df))
print("Số tổ hợp tổng hợp:", len(df_tong_hop))
print("Số lượt dự đoán OOF:", len(df_oof))

print("\nMacro F1 trung bình 5 fold:")

print(
    bang_f1.round(6).to_string()
)
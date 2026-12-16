"""
Huấn luyện Categorical Naive Bayes.

1. Định lý Bayes:

    P(c|X) = P(X|c) * P(c) / P(X)

2. Giả định độc lập có điều kiện:

    P(X|c) = product(P(x_j|c))

3. Laplace Smoothing:

    P(x_j = g|c) = (N_jgc + alpha)
                   / (N_c + 3 * alpha)

Trong đó:
    c: Lớp phân loại.
    j: SNP thứ j.
    g: Genotype thuộc {0, 1, 2}.
    N_jgc: Số cá thể lớp c có genotype g tại SNP j.
    N_c: Số cá thể Training thuộc lớp c.
    alpha: Hệ số smoothing.

4. Prior probability:

    P(c) = N_c / N_train

5. Dự đoán:

    y_pred = argmax_c(
        log(P(c)) + sum(log(P(x_j|c)))
    )

6. Hyperparameter:

    alpha = 1.0
    fit_prior = True
    min_categories = 3

Sử dụng toàn bộ SNP sau LD pruning.
Mode Imputation học từ Training.
Không scaling, không chọn thêm feature.
Chưa tuning hyperparameter.
Không sử dụng Test.
"""

from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
import sklearn

from sklearn.naive_bayes import CategoricalNB

from threadpoolctl import threadpool_limits

from pipeline_ml import (
    goc,
    file_cp,
    cac_cap,
    cac_panel_ref,
    cac_panel_aim,
    doc_du_lieu,
    tinh_metrics
)

from kiem_tra_maf_mac import (
    ghi_json,
    bam_cac_file
)

if len(sys.argv) != 4:

    raise SystemExit(
        "Cách chạy: python huan_luyen_nb.py "
        "<Fold> <Cap> <Panel>"
    )

fold = int(sys.argv[1])
cap = sys.argv[2]
panel = sys.argv[3]

assert 1 <= fold <= 5
assert cap in cac_cap

assert panel in (
    cac_panel_ref + cac_panel_aim
)

thu_muc = (
    goc / "data/processed/ml_benchmark"
    / f"NB/fold{fold}/{cap}/{panel}"
)

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = thu_muc / "checkpoint.json"

if file_checkpoint.exists():

    raise SystemExit(
        "Checkpoint đã tồn tại."
    )


# Đọc dữ liệu
du_lieu = doc_du_lieu(
    fold, cap, panel
)

X_train = du_lieu["X_train"]
X_val = du_lieu["X_val"]

y_train = du_lieu["y_train"]
y_val = du_lieu["y_val"]

cac_lop = np.array(
    du_lieu["Danh_sach_lop"]
)

so_lop = len(cac_lop)

assert X_train.shape[1] == X_val.shape[1]

assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)

assert np.isin(
    X_train, [0, 1, 2]
).all()

assert np.isin(
    X_val, [0, 1, 2]
).all()


# Khởi tạo Naive Bayes
tham_so = {
    "alpha": 1.0,
    "fit_prior": True,
    "min_categories": 3
}

model = CategoricalNB(
    **tham_so
)


# Huấn luyện và dự đoán
with threadpool_limits(limits=4):

    bat_dau = perf_counter()

    model.fit(
        X_train,
        y_train
    )

    thoi_gian_train = (
        perf_counter() - bat_dau
    )

    assert np.array_equal(
        model.classes_,
        np.arange(so_lop)
    )

    assert model.n_features_in_ == (
        X_train.shape[1]
    )

    assert (
        model.n_categories_ == 3
    ).all()

    assert np.isclose(
        model.class_count_.sum(),
        len(y_train)
    )

    bat_dau = perf_counter()

    y_pred = model.predict(X_val)

    thoi_gian_predict = (
        perf_counter() - bat_dau
    )


# Tính Metrics
metrics, cm = tinh_metrics(
    y_val,
    y_pred,
    so_lop
)

assert cm.sum() == len(y_val)


# Lưu dự đoán Validation
df_du_doan = pd.DataFrame({
    "SampleID": du_lieu["SampleID_val"],
    "Nhan_that": cac_lop[y_val],
    "Nhan_du_doan": cac_lop[y_pred],
    "Du_doan_dung": y_val == y_pred
})

assert df_du_doan["SampleID"].is_unique

file_du_doan = (
    thu_muc / "du_doan_validation.csv"
)

df_du_doan.to_csv(
    file_du_doan,
    index=False
)


# Lưu Confusion Matrix
df_cm = pd.DataFrame(
    cm,
    index=cac_lop,
    columns=cac_lop
)

file_cm = thu_muc / "confusion_matrix.csv"

df_cm.to_csv(
    file_cm,
    index_label="Nhan_that"
)


# Lưu danh sách SNP
file_snp = thu_muc / "danh_sach_snp.txt"

file_snp.write_text(
    "\n".join(
        du_lieu["Danh_sach_SNP"]
    ) + "\n",
    encoding="utf-8"
)


# Lưu Metrics
ket_qua = {
    "Model": "NB",
    "Fold": fold,
    "Cap": cap,
    "Panel": panel,
    "So_train": len(X_train),
    "So_validation": len(X_val),
    "So_SNP": X_train.shape[1],
    "So_lop": so_lop,
    "Missing_train": du_lieu["Missing_train"],
    "Missing_validation": du_lieu["Missing_val"],
    **metrics,
    "Thoi_gian_train_s": thoi_gian_train,
    "Thoi_gian_predict_s": thoi_gian_predict
}

file_metrics = thu_muc / "metrics.csv"

pd.DataFrame([ket_qua]).to_csv(
    file_metrics,
    index=False
)


# Checkpoint
ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        **ket_qua,
        "Bien_the": "CategoricalNB",
        "Hyperparameter": tham_so,
        "Danh_sach_lop": cac_lop.tolist(),
        "Gia_tri_dien": du_lieu["Gia_tri_dien"],
        "Scaling": False,
        "Feature_Selection_bo_sung": False,
        "Da_tuning": False,
        "Su_dung_test": False,
        "Phien_ban": {
            "Python": sys.version,
            "NumPy": np.__version__,
            "Pandas": pd.__version__,
            "Scikit_learn": sklearn.__version__
        },
        "SHA256_nguon": bam_cac_file([
            file_cp,
            Path(__file__).resolve().parent
            / "pipeline_ml.py"
        ]),
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_du_doan,
            file_cm,
            file_snp,
            file_metrics
        ])
    }
)

print(f"Fold {fold} - Cap {cap} - {panel}")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

for ten, gia_tri in metrics.items():

    print(f"{ten}: {gia_tri:.6f}")

print(
    f"Thời gian train: "
    f"{thoi_gian_train:.4f} s"
)

print(
    f"Thời gian predict: "
    f"{thoi_gian_predict:.4f} s"
)
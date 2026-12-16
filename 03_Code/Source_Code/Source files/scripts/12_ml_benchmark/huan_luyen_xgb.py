"""
Huấn luyện XGBoost cho phân loại nguồn gốc di truyền.

1. Gradient Boosting:

    F_tc(x) = F_(t-1)c(x) + eta * f_tc(x)

    t: Vòng boosting.
    c: Lớp phân loại.
    eta: Learning rate.
    f_tc: Cây được bổ sung tại vòng t cho lớp c.

2. Softmax:

    P(c|x) = exp(F_c(x)) / sum(exp(F_k(x)))

    C: Tổng số lớp.

3. Multiclass Log Loss:

    L = -sum(log(P(y_i|x_i))) / N

    N: Số cá thể.
    y_i: Nhãn thật của cá thể i.

4. Hàm mục tiêu có regularization:

    Objective = sum(loss_i) + sum(Omega_t)

    Omega_t = gamma * T_t
              + lambda / 2 * sum(w_j^2)
              + alpha * sum(abs(w_j))

    T_t: Số lá của cây.
    w_j: Trọng số tại lá j.

5. Dự đoán:

    y_pred = argmax_c P(c|x)

6. Tỷ lệ SNP được sử dụng:

    R = N_used / N_input * 100

    N_used: Số SNP xuất hiện trong các node chia.
    N_input: Tổng số SNP đầu vào.

Sử dụng toàn bộ SNP sau LD pruning.
Mode Imputation học từ Training.
Không scaling, không lọc thêm SNP.
Chưa tuning hyperparameter.
Không Early Stopping trên Validation.
Không sử dụng Test.
"""

from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
import sklearn
import xgboost

from xgboost import XGBClassifier

from threadpoolctl import threadpool_limits

from pipeline_ml import (
    goc, file_cp,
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
        "Cách chạy: python huan_luyen_xgb.py "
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
    / f"XGB/fold{fold}/{cap}/{panel}"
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

assert np.array_equal(
    np.unique(y_train),
    np.arange(so_lop)
)


# Khởi tạo XGBoost
tham_so = {
    "booster": "gbtree",
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "max_bin": 4,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 1.0,
    "gamma": 0.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "random_state": 42,
    "n_jobs": 4
}

model = XGBClassifier(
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

    bat_dau = perf_counter()

    y_pred = model.predict(X_val)

    thoi_gian_predict = (
        perf_counter() - bat_dau
    )

assert np.array_equal(
    model.classes_,
    np.arange(so_lop)
)

assert model.n_features_in_ == (
    X_train.shape[1]
)


# SNP thực sự được sử dụng
booster = model.get_booster()

so_vong = int(
    booster.num_boosted_rounds()
)

assert so_vong == tham_so["n_estimators"]

weight = booster.get_score(
    importance_type="weight"
)

gain = booster.get_score(
    importance_type="gain"
)

total_gain = booster.get_score(
    importance_type="total_gain"
)

assert set(weight) == set(gain)
assert set(weight) == set(total_gain)

ds_snp = du_lieu["Danh_sach_SNP"]

cac_snp = []

for feature, so_luot in weight.items():

    # NumPy đầu vào được XGBoost đặt tên f0, f1,...
    assert feature.startswith("f")

    cot = int(feature[1:])

    assert 0 <= cot < len(ds_snp)

    cac_snp.append({
        "SNP": ds_snp[cot],
        "Cot_feature": cot,
        "So_luot_chia": int(so_luot),
        "Gain": float(gain[feature]),
        "Total_gain": float(
            total_gain[feature]
        )
    })

df_snp_su_dung = pd.DataFrame(
    cac_snp,
    columns=[
        "SNP",
        "Cot_feature",
        "So_luot_chia",
        "Gain",
        "Total_gain"
    ]
).sort_values(
    "Total_gain",
    ascending=False,
    kind="stable"
)

so_snp_su_dung = int(
    len(df_snp_su_dung)
)

assert df_snp_su_dung["SNP"].is_unique

assert so_snp_su_dung <= X_train.shape[1]

ty_le_snp = float(
    100 * so_snp_su_dung
    / X_train.shape[1]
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


# Lưu SNP đầu vào
file_snp = thu_muc / "danh_sach_snp.txt"

file_snp.write_text(
    "\n".join(ds_snp) + "\n",
    encoding="utf-8"
)


# Lưu SNP được sử dụng
file_snp_su_dung = (
    thu_muc / "snp_duoc_su_dung.csv"
)

df_snp_su_dung.to_csv(
    file_snp_su_dung,
    index=False
)


# Lưu Metrics
ket_qua = {
    "Model": "XGB",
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
    "Thoi_gian_predict_s": thoi_gian_predict,
    "So_vong_boosting": so_vong,
    "So_SNP_su_dung": so_snp_su_dung,
    "Ty_le_SNP_su_dung_pct": ty_le_snp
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
        "Hyperparameter": tham_so,
        "Danh_sach_lop": cac_lop.tolist(),
        "Gia_tri_dien": du_lieu["Gia_tri_dien"],
        "Scaling": False,
        "Feature_Selection_bo_sung": False,
        "Early_stopping": False,
        "Da_tuning": False,
        "Su_dung_test": False,
        "Phien_ban": {
            "Python": sys.version,
            "NumPy": np.__version__,
            "Pandas": pd.__version__,
            "Scikit_learn": sklearn.__version__,
            "XGBoost": xgboost.__version__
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
            file_snp_su_dung,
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
    f"Số SNP được sử dụng: "
    f"{so_snp_su_dung}/{X_train.shape[1]}"
)

print(
    f"Tỷ lệ SNP được sử dụng: "
    f"{ty_le_snp:.4f}%"
)

print(
    f"Thời gian train: "
    f"{thoi_gian_train:.4f} s"
)

print(
    f"Thời gian predict: "
    f"{thoi_gian_predict:.4f} s"
)
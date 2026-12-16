"""
Huấn luyện Decision Tree.

1. Gini Impurity:

    Gini(t) = 1 - sum(p_c^2)

    p_c = N_c / N_t

    t: Node đang xét.
    N_c: Số cá thể thuộc lớp c tại node t.
    N_t: Tổng số cá thể tại node t.

2. Mức giảm Gini:

    Delta_Gini = Gini(t)
                 - (N_L / N_t) * Gini(L)
                 - (N_R / N_t) * Gini(R)

    L, R: Node con trái và phải.
    N_L, N_R: Số cá thể tại hai node con.

3. Dự đoán:

    y_pred = argmax_c P(c | leaf)

    leaf: Node lá chứa cá thể cần dự đoán.

4. Tỷ lệ SNP được sử dụng:

    R = N_used / N_input * 100

    N_used: Số SNP khác nhau được dùng để chia node.
    N_input: Tổng số SNP đưa vào mô hình.

Sử dụng toàn bộ SNP sau LD pruning.
Mode Imputation học từ Training.
Không scaling, không lọc thêm feature trước khi fit.
Không giới hạn độ sâu cây trong baseline.
Chưa tuning hyperparameter.
Không sử dụng Test.
"""

from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
import sklearn

from sklearn.tree import DecisionTreeClassifier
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
        "Cách chạy: python huan_luyen_dt.py "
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
    / f"DT/fold{fold}/{cap}/{panel}"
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


# Khởi tạo Decision Tree
tham_so = {
    "criterion": "gini",
    "splitter": "best",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": None,
    "class_weight": None,
    "random_state": 42,
    "ccp_alpha": 0.0
}

model = DecisionTreeClassifier(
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


# Thống kê cấu trúc cây
do_sau = int(model.get_depth())

so_node = int(model.tree_.node_count)

so_la = int(model.get_n_leaves())

# Feature có chỉ số âm là node lá
cot_su_dung = model.tree_.feature

cot_su_dung = cot_su_dung[
    cot_su_dung >= 0
]

cot_su_dung = np.unique(
    cot_su_dung
)

so_snp_su_dung = len(cot_su_dung)

assert so_snp_su_dung <= X_train.shape[1]

assert so_node == 2 * so_la - 1

ty_le_snp = (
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


# Lưu toàn bộ SNP đầu vào
file_snp = thu_muc / "danh_sach_snp.txt"

file_snp.write_text(
    "\n".join(
        du_lieu["Danh_sach_SNP"]
    ) + "\n",
    encoding="utf-8"
)


# Lưu SNP thực sự được cây sử dụng
ds_snp = np.array(
    du_lieu["Danh_sach_SNP"]
)

importance = model.feature_importances_

assert len(importance) == len(ds_snp)

df_snp_su_dung = pd.DataFrame({
    "SNP": ds_snp[cot_su_dung],
    "Cot_feature": cot_su_dung,
    "Importance": importance[cot_su_dung]
})

df_snp_su_dung = (
    df_snp_su_dung.sort_values(
        "Importance",
        ascending=False,
        kind="stable"
    )
)

file_snp_su_dung = (
    thu_muc / "snp_duoc_su_dung.csv"
)

df_snp_su_dung.to_csv(
    file_snp_su_dung,
    index=False
)


# Lưu Metrics
ket_qua = {
    "Model": "DT",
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
    "Do_sau_cay": do_sau,
    "So_node": so_node,
    "So_la": so_la,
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

print("Độ sâu cây:", do_sau)
print("Số node:", so_node)
print("Số lá:", so_la)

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
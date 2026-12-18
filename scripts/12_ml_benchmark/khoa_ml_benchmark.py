"""
Kiem toan ket qua ML Benchmark.

Cong thuc:

    N = M * C * P * F

Trong do:
    M = 4: so model (KNN, NB, DT, XGB).
    C = 7: so cap phan loai.
    P = 6: so panel.
    F = 5: so fold.

    N = 4 * 7 * 6 * 5 = 840.

Kiem tra tinh toan ven file:

    H_thuc_te = SHA256(noi dung file)
    H_thuc_te == H_checkpoint

Trong do:
    H_thuc_te: ma bam cua file hien tai.
    H_checkpoint: ma bam da luu trong checkpoint.

Phuong phap:
    - Kiem tra day du cac to hop huan luyen.
    - Kiem tra trang thai va cau hinh thuc nghiem.
    - Doi chieu SHA256 nguon, script va dau ra.
    - Su dung cache SHA256 de tranh bam lai cung mot file.

Gia dinh:
    - Checkpoint da duoc tao sau khi huan luyen thanh cong.
    - Cac duong dan SHA256 tinh tu thu muc goc du an.
    - Khong huan luyen lai, khong doc genotype Test.
    - Chua lua chon model hay phuong phap AIM toi uu.
"""

from pathlib import Path
from itertools import product
import hashlib
import json


goc = Path(__file__).resolve().parents[2]

thu_muc = goc / "data/processed/ml_benchmark"
thu_muc_script = goc / "scripts/12_ml_benchmark"
tong_hop = thu_muc / "tong_hop"

cac_model = ["KNN", "NB", "DT", "XGB"]
cac_cap = ["5", "26", "AFR", "AMR", "EAS", "EUR", "SAS"]
cac_panel = ["Gabara5", "Kidd55", "Seldin128", "GST", "In", "MI"]
cac_fold = range(1, 6)

cache_sha256 = {}
cac_checkpoint = set()


def yeu_cau(dieu_kien, thong_bao):
    if not dieu_kien:
        raise ValueError(thong_bao)


def doc_json(file):
    with file.open("r", encoding="utf-8") as f:
        return json.load(f)


def tinh_sha256(file):
    file = file.resolve()

    yeu_cau(file.is_file(), f"Thieu file: {file}")

    if file not in cache_sha256:
        with file.open("rb") as f:
            cache_sha256[file] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

    return cache_sha256[file]


def kiem_tra_sha256(file, sha256):
    yeu_cau(
        tinh_sha256(file) == sha256,
        f"SHA256 khong khop: {file}"
    )


def kiem_tra_danh_sach_sha256(danh_sach):
    yeu_cau(
        isinstance(danh_sach, dict) and len(danh_sach) > 0,
        "Danh sach SHA256 khong hop le"
    )

    for duong_dan, sha256 in danh_sach.items():
        kiem_tra_sha256(goc / duong_dan, sha256)


def kiem_tra_checkpoint(file, file_script):
    cp = doc_json(file)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        f"Trang thai khong hop le: {file}"
    )

    yeu_cau(
        cp["Su_dung_test"] is False,
        f"Phat hien su dung Test: {file}"
    )

    yeu_cau(
        cp["Da_tuning"] is False,
        f"Phat hien tuning: {file}"
    )

    kiem_tra_danh_sach_sha256(cp["SHA256_nguon"])
    kiem_tra_danh_sach_sha256(cp["SHA256_dau_ra"])

    sha256_script = cp["SHA256_script"]

    if isinstance(sha256_script, dict):
        kiem_tra_danh_sach_sha256(sha256_script)

    elif isinstance(sha256_script, str):
        kiem_tra_sha256(file_script, sha256_script)

    else:
        raise ValueError(f"SHA256_script khong hop le: {file}")

    tinh_sha256(file)
    cac_checkpoint.add(file.resolve())

    return cp


# Kiem tra 840 checkpoint huan luyen

so_luot = 0
tong_oof = 0

for model in cac_model:

    so_luot_model = 0
    so_oof_model = 0
    checkpoint_du_kien = set()

    for fold, cap, panel in product(
        cac_fold, cac_cap, cac_panel
    ):

        file = (
            thu_muc / model / f"fold{fold}"
            / cap / panel / "checkpoint.json"
        )

        checkpoint_du_kien.add(file.resolve())

        file_script = (
            thu_muc_script
            / f"huan_luyen_{model.lower()}.py"
        )

        cp = kiem_tra_checkpoint(file, file_script)

        yeu_cau(cp["Model"] == model, f"Sai model: {file}")
        yeu_cau(cp["Fold"] == fold, f"Sai fold: {file}")
        yeu_cau(str(cp["Cap"]) == cap, f"Sai cap: {file}")
        yeu_cau(cp["Panel"] == panel, f"Sai panel: {file}")

        yeu_cau(
            cp["Scaling"] is False,
            f"Phat hien Scaling: {file}"
        )

        yeu_cau(
            cp["Feature_Selection_bo_sung"] is False,
            f"Phat hien Feature Selection: {file}"
        )

        if model == "XGB":
            yeu_cau(
                cp["Early_stopping"] is False,
                f"Phat hien Early Stopping: {file}"
            )

        yeu_cau(
            cp["So_SNP"] > 0,
            f"So SNP khong hop le: {file}"
        )

        for metric in [
            "Accuracy",
            "Balanced_Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1"
        ]:
            yeu_cau(
                0 <= cp[metric] <= 1,
                f"Metric khong hop le: {file}, {metric}"
            )

        if model in ["DT", "XGB"]:
            yeu_cau(
                0 <= cp["So_SNP_su_dung"] <= cp["So_SNP"],
                f"So SNP su dung khong hop le: {file}"
            )

        so_luot_model += 1
        so_oof_model += cp["So_validation"]

    checkpoint_thuc_te = {
        file.resolve()
        for file in (thu_muc / model).rglob("checkpoint.json")
    }

    yeu_cau(
        checkpoint_thuc_te == checkpoint_du_kien,
        f"Thieu hoac thua checkpoint: {model}"
    )

    yeu_cau(so_luot_model == 210, f"Sai so luot: {model}")
    yeu_cau(so_oof_model == 46098, f"Sai so OOF: {model}")

    so_luot += so_luot_model
    tong_oof += so_oof_model

    print(
        f"{model}: {so_luot_model}/210 checkpoint, "
        f"{so_oof_model} OOF - OK"
    )


# Kiem tra checkpoint tong hop tung model

for model in cac_model:

    file = tong_hop / model / "checkpoint.json"

    cp = kiem_tra_checkpoint(
        file,
        thu_muc_script / "tong_hop_ket_qua_ml.py"
    )

    yeu_cau(cp["Model"] == model, f"Sai model: {file}")

    yeu_cau(
        cp["So_luot_huan_luyen"] == 210,
        f"Sai so luot huan luyen: {file}"
    )

    yeu_cau(
        cp["So_to_hop_tong_hop"] == 42,
        f"Sai so to hop: {file}"
    )

    yeu_cau(
        cp["So_luot_du_doan_OOF"] == 46098,
        f"Sai so OOF: {file}"
    )

    print(f"Tong hop {model}: OK")


# Kiem tra checkpoint tong hop ca 4 model

file = tong_hop / "tat_ca_model/checkpoint.json"

cp = kiem_tra_checkpoint(
    file,
    thu_muc_script / "tong_hop_ml_benchmark.py"
)

thong_ke_du_kien = {
    "So_model": 4,
    "So_cap": 7,
    "So_panel": 6,
    "So_fold": 5,
    "So_luot_huan_luyen": 840,
    "So_to_hop_tong_hop": 168,
    "So_luot_du_doan_OOF": 184392,
    "Metric_chinh": "Macro_F1_mean"
}

for ten, gia_tri in thong_ke_du_kien.items():
    yeu_cau(
        cp[ten] == gia_tri,
        f"Sai thong ke tong hop: {ten}"
    )

yeu_cau(so_luot == 840, "Sai tong so luot huan luyen")
yeu_cau(tong_oof == 184392, "Sai tong so OOF")

yeu_cau(
    len(cac_checkpoint) == 845,
    "Sai tong so checkpoint"
)

print("Tong hop 4 model: OK")
print(f"Tong checkpoint: {len(cac_checkpoint)}")
print(f"So file da tinh SHA256: {len(cache_sha256)}")
print(f"Tong luot huan luyen: {so_luot}")
print(f"Tong luot OOF: {tong_oof}")
"""
Kiem toan kha nang tai lap cac bang thong ke.

Cong thuc:

    H_goc = SHA256(file_goc)
    H_moi = SHA256(file_tai_tinh)

    H_goc == H_moi

Trong do:
    H_goc: ma bam cua bang thong ke ban dau.
    H_moi: ma bam cua bang thong ke sau khi tai tinh.

So bang thong ke:

    N = 6 + 7 + 1 + 1 = 15

Phuong phap:
    - Sao luu 15 bang thong ke.
    - Chay lai 4 script thong ke tu ket qua da kiem chung.
    - So sanh SHA256 truoc va sau khi tai tinh.
    - Khoi phuc cac bang thong ke goc.
    - Khoa ket qua ML Benchmark neu tat ca kiem tra dat.

Gia dinh:
    - Khong thay doi du lieu trong luc kiem toan.
    - Cung moi truong Python va thu vien.
    - Khong huan luyen lai model.
    - Khong su dung Test.
    - Chua lua chon huong toi uu.
"""

import shutil
import subprocess
import sys
import tempfile


file_khoa = thu_muc / "khoa_ml_benchmark.json"

yeu_cau(
    not file_khoa.exists(),
    f"ML Benchmark da duoc khoa: {file_khoa}"
)

thu_muc_chung = tong_hop / "tat_ca_model"

cac_bang_hieu_nang = [
    "so_sanh_5_metric.csv",
    "aim_tot_nhat_theo_model.csv",
    "to_hop_tot_nhat_theo_cap.csv",
    "so_sanh_aim_tham_chieu.csv",
    "macro_f1_4_model.csv",
    "macro_f1_aim_tot_nhat.csv"
]

cac_bang_thoi_gian = [
    "thoi_gian_theo_to_hop.csv",
    "tong_thoi_gian_theo_model.csv",
    "tong_thoi_gian_theo_cap.csv",
    "thoi_gian_theo_loai_panel.csv",
    "so_sanh_thoi_gian_aim_ref.csv",
    "train_mean_aim.csv",
    "predict_mean_aim.csv"
]

ke_hoach_kiem_toan = {
    "so_sanh_hieu_nang_ml.py": [
        thu_muc_chung / "so_sanh_hieu_nang" / ten
        for ten in cac_bang_hieu_nang
    ],

    "so_sanh_thoi_gian_ml.py": [
        thu_muc_chung / "so_sanh_thoi_gian" / ten
        for ten in cac_bang_thoi_gian
    ],

    "thong_ke_snp_dt.py": [
        tong_hop / "DT/thong_ke_snp_dt.csv"
    ],

    "thong_ke_snp_xgb.py": [
        tong_hop / "XGB/thong_ke_snp_xgb.csv"
    ]
}

cac_file_thong_ke = [
    file
    for cac_file in ke_hoach_kiem_toan.values()
    for file in cac_file
]

yeu_cau(
    len(set(cac_file_thong_ke)) == 15,
    "Sai so bang thong ke"
)


# Tinh SHA256 khong su dung cache

def tinh_sha256_moi(file):
    with file.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


sha256_goc = {
    file: tinh_sha256_moi(file)
    for file in cac_file_thong_ke
}


# Sao luu cac bang thong ke

thu_muc_sao_luu = Path(
    tempfile.mkdtemp(
        prefix="sao_luu_ml_",
        dir=thu_muc
    )
)

for file in cac_file_thong_ke:

    file_sao_luu = (
        thu_muc_sao_luu / file.relative_to(goc)
    )

    file_sao_luu.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(file, file_sao_luu)

    yeu_cau(
        tinh_sha256_moi(file_sao_luu)
        == sha256_goc[file],
        f"Sao luu khong khop: {file}"
    )


# Tai tinh va doi chieu

so_bang_khop = 0

try:

    for ten_script, cac_file in ke_hoach_kiem_toan.items():

        file_script = thu_muc_script / ten_script

        tinh_sha256(file_script)

        # Xoa bang cu sau khi da sao luu
        # De dam bao script phai tao lai bang moi

        for file in cac_file:
            file.unlink()

        ket_qua = subprocess.run(
            [sys.executable, str(file_script)],
            cwd=goc,
            capture_output=True,
            text=True,
            errors="replace"
        )

        yeu_cau(
            ket_qua.returncode == 0,
            f"Loi khi chay {ten_script}:\n"
            f"{ket_qua.stdout}\n"
            f"{ket_qua.stderr}"
        )

        for file in cac_file:

            yeu_cau(
                file.is_file(),
                f"Khong tao lai duoc file: {file}"
            )

            yeu_cau(
                tinh_sha256_moi(file) == sha256_goc[file],
                f"Ket qua tai tinh khong khop: {file}"
            )

            so_bang_khop += 1

        print(
            f"{ten_script}: "
            f"{len(cac_file)}/{len(cac_file)} bang - OK"
        )

finally:

    # Khoi phuc file goc ke ca khi kiem toan loi

    for file in cac_file_thong_ke:

        file_sao_luu = (
            thu_muc_sao_luu / file.relative_to(goc)
        )

        shutil.copy2(file_sao_luu, file)

        yeu_cau(
            tinh_sha256_moi(file) == sha256_goc[file],
            f"Khoi phuc khong khop: {file}"
        )

    shutil.rmtree(thu_muc_sao_luu)


yeu_cau(
    so_bang_khop == 15,
    "Chua kiem toan du 15 bang"
)

for file in cac_file_thong_ke:
    cache_sha256[file.resolve()] = tinh_sha256_moi(file)


# Kiem tra lai cac file da kiem toan

for file, sha256 in cache_sha256.items():

    yeu_cau(
        tinh_sha256_moi(file) == sha256,
        f"File thay doi trong luc kiem toan: {file}"
    )


# Khoa ket qua ML Benchmark

sha256_nguon = {
    file.relative_to(goc).as_posix(): sha256
    for file, sha256 in sorted(cache_sha256.items())
}

du_lieu_khoa = {
    "Trang_thai": "DA_KHOA_KET_QUA",
    "Phan": 8,
    "Ten": "ML Benchmark",
    "So_model": 4,
    "Danh_sach_model": cac_model,
    "So_cap": 7,
    "Danh_sach_cap": cac_cap,
    "So_panel": 6,
    "Danh_sach_panel": cac_panel,
    "Phuong_phap_AIM": ["GST", "In", "MI"],
    "So_fold": 5,
    "So_ca_the_train": 2561,
    "So_luot_huan_luyen": 840,
    "So_to_hop_tong_hop": 168,
    "So_luot_du_doan_OOF": 184392,
    "So_checkpoint_da_kiem_toan": 845,
    "So_bang_thong_ke_da_kiem_toan": 15,
    "So_bang_tai_tinh_khop": so_bang_khop,
    "So_file_da_kiem_toan": len(sha256_nguon),

    "Cau_hinh_AIM_baseline": {
        "Top_pct": 1.0,
        "Cua_so_kb": 500,
        "Nguong_r2": 0.5,
        "Chien_luoc": "Union",
        "Giu_toan_bo_SNP_sau_pruning": True
    },

    "Metric_chinh": "Macro_F1_mean",
    "Scaling": False,
    "Feature_Selection_bo_sung": False,
    "Da_tuning": False,
    "Su_dung_test": False,
    "CV_la_danh_gia_phat_trien": True,

    "Muc_tieu_toi_uu": "Mot huong thong nhat cho 7 cap",
    "Da_chon_model_toi_uu": False,
    "Da_chon_phuong_phap_AIM_toi_uu": False,
    "Da_chon_cau_hinh_LD_toi_uu": False,
    "Da_chon_Feature_Selection_toi_uu": False,
    "Da_chon_kich_thuoc_panel_toi_uu": False,
    "Co_dinh_kich_thuoc_panel": False,
    "Fit_model_cuoi_cung": False,
    "Danh_gia_test_cuoi_cung": False,

    "SHA256_nguon": sha256_nguon,
    "SHA256_script": tinh_sha256_moi(
        Path(__file__)
    )
}

file_tam = file_khoa.with_suffix(".json.tmp")

with file_tam.open("w", encoding="utf-8") as f:
    json.dump(
        du_lieu_khoa,
        f,
        ensure_ascii=False,
        indent=4
    )

file_tam.replace(file_khoa)

print(f"So bang thong ke khop: {so_bang_khop}/15")
print(f"So file da kiem toan: {len(sha256_nguon)}")
print(f"SHA256 khoa: {tinh_sha256_moi(file_khoa)}")
print("ML Benchmark: DA_KHOA_KET_QUA")
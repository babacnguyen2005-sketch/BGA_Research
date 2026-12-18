"""
Lap ke hoach danh gia ML cho cac panel AIM.

So cau hinh ML:

    N = F * C * A * S * L * M
      = 5 * 7 * 54 * 13 * 5 * 4
      = 491400

F: So fold.
C: So cap phan loai.
A: So cau hinh AIM.
S: So luot Feature Selection.
L: So muc K.
M: So model.

So luot fit sau khi loai panel trung:

    N_fit = M * sum(P_fc) = 268244

P_fc: So panel khac nhau trong tung Fold-Cap.

Doi chieu panel:

    H(S) = SHA256(sort(S).astype("<u4").tobytes())

S: Mang Cot_FS cua panel.

Hai panel trung nhau khi co cung SHA256 va cung mang
Cot_FS theo dung thu tu trong cung Fold-Cap.

PanelID cua FS la chuoi, vi du P001.
PanelID cua AIM la so nguyen, bat dau tu 0.
Khong dung PanelID de xac dinh hai panel trung nhau.

So luot tai su dung tiem nang:

    N_reuse = M * sum(|P_AIM giao P_FS|)

So luot fit moi toi thieu:

    N_new = N_fit - N_reuse

Uoc luong thoi gian:

    T = sum(n_fc_k_m * t_fc_k_m) / 3600

n_fc_k_m: So luot fit moi theo Fold, Cap, K va Model.
t_fc_k_m: Thoi gian train va predict trung binh tu FS.
T: Thoi gian uoc luong tinh bang gio.

Kiem tra checkpoint, SHA256, anh xa SNP, thu tu cot,
tap mau va metrics cua cac panel da danh gia.

Panel trung nhau chi duoc danh dau tai su dung tiem nang.
Can xac nhan model, hyperparameter, seed, preprocessing
va moi truong phan mem truoc khi tai su dung ket qua.

Thoi gian uoc luong chua tinh day du I/O va checkpoint.

Giu nguyen 4 model, 11 FS, 3 Random seed va 5 muc K.
Khong thay doi panel, khong tuning, khong doc ma tran
genotype, khong fit ML va khong su dung held-out Test.
"""

import argparse
import hashlib
import time

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import phase9_core as core
import chuan_bi_panel_aim as aim


THU_MUC_AIM = core.PHASE9 / "02_so_sanh_aim"

THU_MUC_ML_FS = (
    core.FS_ROOT / "danh_gia_feature_selection"
)

THU_MUC_RA = THU_MUC_AIM / "ke_hoach_ml"

FILE_CP_AIM = (
    THU_MUC_AIM / "tong_hop/checkpoint.json"
)

FILE_CP_ML_FS = (
    THU_MUC_ML_FS / "tong_hop/checkpoint.json"
)

SHA_AIM = (
    "2795320c5e0dbcbbdf560422a035de28e"
    "401e5bfda39c7f13895e8ff297f0287"
)

SHA_ML_FS = (
    "42b9e7304a4ee6f372865d1fdd2b7f2cd"
    "687c2dc9c1bfc6c04694ca23b74da8c"
)

CAC_MODEL = ["KNN", "NB", "DT", "XGB"]

CAC_K = [50, 100, 200, 500, 1000]

CAC_METRICS = [
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

FILE_SCRIPT = Path(__file__).resolve()

yeu_cau = core.yeu_cau


def doc_csv(file):
    return pd.read_csv(
        file,
        dtype={
            "Cap": str,
            "VariantID": str,
            "SHA256_panel": str
        },
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def doc_csv_fs(file):
    return pd.read_csv(
        file,
        dtype={
            "Cap": str,
            "PanelID": str,
            "VariantID": str,
            "SHA256_panel": str
        },
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def luu_csv(df, file):
    df.to_csv(
        file,
        index=False,
        encoding="utf-8-sig"
    )

    df_luu = doc_csv(file)

    yeu_cau(
        df_luu.shape == df.shape
        and df_luu.columns.tolist() == df.columns.tolist(),
        f"Sai bang da luu: {file}"
    )


def bam_file(cac_file):
    return {
        core.ten_file(file): core.sha256_file(file)
        for file in cac_file
    }


def bam_panel(cot):
    return hashlib.sha256(
        np.asarray(cot, dtype="<u4").tobytes()
    ).hexdigest()


def kiem_tra_checkpoint(file):
    cp = core.doc_json(file)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        f"Checkpoint chua kiem chung: {file}"
    )

    yeu_cau(
        cp.get("Su_dung_test") is False,
        f"Khong xac nhan duoc Test: {file}"
    )

    for ten in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra",
        "SHA256_checkpoint"
    ]:
        if ten in cp:
            core.kiem_tra_danh_sach_sha(cp[ten])

    return cp


def kiem_tra_dau_vao():
    core.doc_khoa()
    core.load_cv()

    core.kiem_tra_sha(FILE_CP_AIM, SHA_AIM)
    core.kiem_tra_sha(FILE_CP_ML_FS, SHA_ML_FS)

    cp_aim = kiem_tra_checkpoint(FILE_CP_AIM)
    cp_ml_fs = kiem_tra_checkpoint(FILE_CP_ML_FS)

    yeu_cau(
        cp_aim["Buoc"] == "9.3a"
        and cp_aim["So_to_hop_fold_cap"] == 35
        and cp_aim["So_cau_hinh"] == 122850
        and cp_aim["So_cau_hinh_kha_thi"] == 122850
        and cp_aim["So_panel_khac_nhau"] == 67061
        and cp_aim["So_nhom_AIM_day_du"] == 40950
        and cp_aim["So_luot_fit_ML_tiem_nang"] == 268244
        and cp_aim["So_luot_fit_ML_moi"] == 0,
        "Sai checkpoint AIM"
    )

    return cp_aim, cp_ml_fs


def doc_panel_fs(fold, cap, cp_ml_fs):
    thu_muc = THU_MUC_ML_FS / f"fold{fold}" / cap
    file_cp = thu_muc / "checkpoint.json"

    core.kiem_tra_sha(
        file_cp,
        core.tim_sha(
            cp_ml_fs,
            core.ten_file(file_cp)
        )
    )

    cp = kiem_tra_checkpoint(file_cp)

    yeu_cau(
        cp["Buoc"] == "9.2d"
        and int(cp["Fold"]) == fold
        and str(cp["Cap"]) == cap
        and cp["So_panel_ly_thuyet"] == 65
        and cp["So_cau_hinh_ML"] == 260
        and cp["Chuan_hoa_thu_tu_cot"] is True
        and cp["Da_tuning"] is False
        and cp["Da_impute"] is False
        and cp["Da_scaling"] is False,
        "Sai checkpoint ML FS"
    )

    file_ke_hoach = thu_muc / "ke_hoach_panel.csv"
    file_snp = thu_muc / "danh_sach_snp_panel.csv"
    file_metrics = thu_muc / "metrics_panel_duy_nhat.csv"

    for file in [file_ke_hoach, file_snp, file_metrics]:
        core.kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    ke_hoach = doc_csv_fs(file_ke_hoach)
    snp = doc_csv_fs(file_snp)
    metrics = doc_csv_fs(file_metrics)

    metadata = core.doc_anh_xa(fold, cap)
    variant_id = metadata["VariantID"].to_numpy()

    yeu_cau(
        len(ke_hoach) == 65
        and not ke_hoach.duplicated(
            ["Phuong_phap", "K"]
        ).any()
        and set(ke_hoach["K"]) == set(CAC_K),
        "Sai ke hoach ML FS"
    )

    for df in [ke_hoach, snp, metrics]:
        yeu_cau(
            (df["Fold"] == fold).all()
            and (df["Cap"] == cap).all()
            and df["PanelID"].str.fullmatch(
                r"P[0-9]+"
            ).all(),
            "Sai Fold-Cap hoac PanelID cua ML FS"
        )

    panel = ke_hoach.drop_duplicates(
        "PanelID"
    ).sort_values("PanelID")

    n_panel = len(panel)

    yeu_cau(
        n_panel == cp["So_panel_duy_nhat"]
        and set(panel["PanelID"]) == set(snp["PanelID"])
        and set(panel["PanelID"]) == set(metrics["PanelID"]),
        "Sai danh sach PanelID FS"
    )

    for cot in ["K", "SHA256_panel"]:
        yeu_cau(
            ke_hoach.groupby("PanelID")[cot]
            .nunique().eq(1).all(),
            f"PanelID FS khong dong nhat: {cot}"
        )

    yeu_cau(
        len(metrics) == n_panel * 4
        and not metrics.duplicated(
            ["PanelID", "Model"]
        ).any()
        and set(metrics["Model"]) == set(CAC_MODEL),
        "Sai metrics ML FS"
    )

    mau = core.chia_mau(fold, cap)

    yeu_cau(
        (
            metrics["So_mau_train"]
            == len(mau["dong_train"])
        ).all()
        and (
            metrics["So_mau_val"]
            == len(mau["dong_val"])
        ).all()
        and (
            metrics["So_lop"]
            == len(mau["Danh_sach_lop"])
        ).all(),
        "Sai tap mau ML FS"
    )

    gia_tri = metrics[CAC_METRICS].to_numpy(dtype=float)

    yeu_cau(
        np.isfinite(gia_tri).all()
        and (gia_tri >= 0).all()
        and (gia_tri <= 1).all(),
        "Metrics FS khong hop le"
    )

    for cot in [
        "Thoi_gian_train_s",
        "Thoi_gian_predict_s"
    ]:
        tg = metrics[cot].to_numpy(dtype=float)

        yeu_cau(
            np.isfinite(tg).all()
            and (tg >= 0).all(),
            f"Sai thoi gian: {cot}"
        )

    metrics["Thoi_gian_fit_s"] = (
        metrics["Thoi_gian_train_s"]
        + metrics["Thoi_gian_predict_s"]
    )

    panel_theo_sha = {}

    nhom_snp = snp.groupby("PanelID", sort=False)
    nhom_metrics = metrics.groupby("PanelID", sort=False)

    for row in panel.itertuples(index=False):
        pid = str(row.PanelID)
        k = int(row.K)

        g = nhom_snp.get_group(pid).sort_values("Cot_model")

        cot = g["Cot_FS"].to_numpy(dtype=np.int64)

        yeu_cau(
            len(cot) == k
            and (g["K"] == k).all()
            and np.array_equal(
                g["Cot_model"].to_numpy(),
                np.arange(k)
            )
            and (cot >= 0).all()
            and (cot < len(metadata)).all()
            and (np.diff(cot) > 0).all(),
            f"Sai cot panel FS: {pid}"
        )

        yeu_cau(
            np.array_equal(
                g["VariantID"].to_numpy(),
                variant_id[cot]
            ),
            f"Sai VariantID panel FS: {pid}"
        )

        sha = bam_panel(cot)

        yeu_cau(
            sha == row.SHA256_panel
            and (g["SHA256_panel"] == sha).all()
            and sha not in panel_theo_sha,
            f"Sai SHA256 panel FS: {pid}"
        )

        m = nhom_metrics.get_group(pid)

        yeu_cau(
            len(m) == 4
            and (m["K"] == k).all()
            and set(m["Model"]) == set(CAC_MODEL),
            f"Sai metrics panel FS: {pid}"
        )

        panel_theo_sha[sha] = {
            "PanelID": pid,
            "cot": cot
        }

    return {
        "panel_theo_sha": panel_theo_sha,
        "metrics": metrics,
        "So_panel": n_panel,
        "file_cp": file_cp
    }


def doc_panel_aim(fold, cap, cp_aim):
    file_cp = (
        THU_MUC_AIM
        / f"fold{fold}"
        / cap
        / "checkpoint_panel.json"
    )

    core.kiem_tra_file(
        file_cp,
        cp_aim["SHA256_checkpoint"]
    )

    cp = kiem_tra_checkpoint(file_cp)

    ke_hoach, offsets, cols = aim.doc_ke_hoach(
        fold,
        cap
    )

    yeu_cau(
        len(ke_hoach) == 3510
        and (ke_hoach["Trang_thai"] == "KHA_THI").all()
        and (ke_hoach["Fold"] == fold).all()
        and (ke_hoach["Cap"].astype(str) == cap).all(),
        "Sai ke hoach AIM"
    )

    panel = ke_hoach.drop_duplicates(
        "PanelID"
    ).sort_values("PanelID")

    yeu_cau(
        len(panel) == cp["So_panel_khac_nhau"]
        and len(offsets) == len(panel) + 1
        and np.array_equal(
            panel["PanelID"].to_numpy(),
            np.arange(len(panel))
        ),
        "Sai so panel AIM"
    )

    return {
        "ke_hoach": ke_hoach,
        "panel": panel,
        "offsets": offsets,
        "cols": cols,
        "file_cp": file_cp
    }


def lap_ke_hoach_fold_cap(
    fold,
    cap,
    cp_aim,
    cp_ml_fs
):
    dl_aim = doc_panel_aim(fold, cap, cp_aim)
    dl_fs = doc_panel_fs(fold, cap, cp_ml_fs)

    panel = dl_aim["panel"]
    offsets = dl_aim["offsets"]
    cols = dl_aim["cols"]

    metrics = dl_fs["metrics"]
    panel_fs = dl_fs["panel_theo_sha"]

    thoi_gian = metrics.groupby(
        ["K", "Model"]
    )["Thoi_gian_fit_s"].agg(
        ["mean", "median", "max"]
    )

    yeu_cau(
        set(thoi_gian.index)
        == set(product(CAC_K, CAC_MODEL)),
        "Thieu thoi gian tham chieu theo K va Model"
    )

    so_cau_hinh = (
        dl_aim["ke_hoach"]
        .groupby("PanelID")
        .size()
        .to_dict()
    )

    cac_dong = []
    n_trung = 0

    for row in panel.itertuples(index=False):
        pid = int(row.PanelID)
        k = int(row.K)
        sha = row.SHA256_panel

        cot = cols[offsets[pid]:offsets[pid + 1]]

        yeu_cau(
            len(cot) == k
            and (np.diff(cot) > 0).all()
            and bam_panel(cot) == sha,
            f"Sai panel AIM: {pid}"
        )

        pid_fs = ""
        trung = sha in panel_fs

        if trung:
            thong_tin = panel_fs[sha]

            yeu_cau(
                np.array_equal(cot, thong_tin["cot"]),
                "Trung SHA256 nhung khac panel"
            )

            pid_fs = thong_tin["PanelID"]
            n_trung += 1

        for model in CAC_MODEL:
            tg = thoi_gian.loc[(k, model)]

            trang_thai = (
                "CHO_XAC_NHAN_TAI_SU_DUNG"
                if trung
                else "CAN_FIT_MOI"
            )

            cac_dong.append({
                "Fold": fold,
                "Cap": cap,
                "PanelID": pid,
                "K": k,
                "Model": model,
                "SHA256_panel": sha,
                "So_cau_hinh_dung_chung":
                    int(so_cau_hinh[pid]),
                "Trung_panel_9_2d": bool(trung),
                "PanelID_9_2d": pid_fs,
                "Trang_thai": trang_thai,
                "Da_xac_nhan_tai_su_dung": False,
                "Thoi_gian_tham_chieu_mean_s":
                    float(tg["mean"]),
                "Thoi_gian_tham_chieu_median_s":
                    float(tg["median"]),
                "Thoi_gian_tham_chieu_max_s":
                    float(tg["max"]),
                "Uoc_luong_fit_moi_s":
                    0.0 if trung else float(tg["mean"])
            })

    ke_hoach = pd.DataFrame(cac_dong)
    n_panel = len(panel)

    yeu_cau(
        len(ke_hoach) == n_panel * 4
        and not ke_hoach.duplicated(
            ["PanelID", "Model"]
        ).any()
        and ke_hoach["So_cau_hinh_dung_chung"].sum()
        == 14040
        and ke_hoach["Trung_panel_9_2d"].sum()
        == n_trung * 4
        and np.array_equal(
            ke_hoach["Trung_panel_9_2d"].to_numpy(),
            ke_hoach["PanelID_9_2d"].ne("").to_numpy()
        ),
        "Sai ke hoach ML AIM"
    )

    tong_hop = {
        "Fold": fold,
        "Cap": cap,
        "So_cau_hinh_ML": 14040,
        "So_panel_AIM": n_panel,
        "So_panel_FS": dl_fs["So_panel"],
        "So_panel_trung_FS": n_trung,
        "So_luot_fit_sau_dedup": n_panel * 4,
        "So_luot_tai_su_dung_tiem_nang":
            n_trung * 4,
        "So_luot_fit_moi_toi_thieu":
            (n_panel - n_trung) * 4,
        "So_luot_fit_moi_toi_da":
            n_panel * 4,
        "Uoc_luong_gio_fit_moi": float(
            ke_hoach["Uoc_luong_fit_moi_s"].sum() / 3600
        ),
        "Uoc_luong_gio_khong_tai_su_dung": float(
            ke_hoach["Thoi_gian_tham_chieu_mean_s"]
            .sum() / 3600
        )
    }

    return ke_hoach, tong_hop, [
        dl_aim["file_cp"],
        dl_fs["file_cp"]
    ]


def tong_hop_model_k(ke_hoach):
    df = ke_hoach.copy()

    df["Can_fit_moi"] = (
        ~df["Trung_panel_9_2d"]
    ).astype(int)

    df["Tai_su_dung_tiem_nang"] = (
        df["Trung_panel_9_2d"].astype(int)
    )

    bang = df.groupby(
        ["Model", "K"],
        as_index=False
    ).agg(
        So_luot_fit=("PanelID", "size"),
        So_luot_tai_su_dung_tiem_nang=(
            "Tai_su_dung_tiem_nang", "sum"
        ),
        So_luot_fit_moi_toi_thieu=(
            "Can_fit_moi", "sum"
        ),
        Uoc_luong_thoi_gian_s=(
            "Uoc_luong_fit_moi_s", "sum"
        ),
        Uoc_luong_khong_tai_su_dung_s=(
            "Thoi_gian_tham_chieu_mean_s", "sum"
        )
    )

    bang["Uoc_luong_gio"] = (
        bang["Uoc_luong_thoi_gian_s"] / 3600
    )

    bang["Uoc_luong_gio_khong_tai_su_dung"] = (
        bang["Uoc_luong_khong_tai_su_dung_s"] / 3600
    )

    return bang


def luu_ket_qua(
    ke_hoach,
    df_fold_cap,
    cac_file_nguon,
    thu_muc,
    toan_bo
):
    core.ensure_dir(thu_muc)

    df_model_k = tong_hop_model_k(ke_hoach)

    df_model = df_model_k.groupby(
        "Model",
        as_index=False
    )[
        [
            "So_luot_fit",
            "So_luot_tai_su_dung_tiem_nang",
            "So_luot_fit_moi_toi_thieu",
            "Uoc_luong_gio",
            "Uoc_luong_gio_khong_tai_su_dung"
        ]
    ].sum()

    df_cap = df_fold_cap.groupby(
        "Cap",
        as_index=False
    )[
        [
            "So_cau_hinh_ML",
            "So_panel_AIM",
            "So_panel_trung_FS",
            "So_luot_fit_sau_dedup",
            "So_luot_tai_su_dung_tiem_nang",
            "So_luot_fit_moi_toi_thieu",
            "Uoc_luong_gio_fit_moi"
        ]
    ].sum()

    n_fit = len(ke_hoach)

    n_reuse = int(
        ke_hoach["Trung_panel_9_2d"].sum()
    )

    n_new = n_fit - n_reuse

    n_config = int(
        ke_hoach["So_cau_hinh_dung_chung"].sum()
    )

    yeu_cau(
        not ke_hoach.duplicated(
            ["Fold", "Cap", "PanelID", "Model"]
        ).any()
        and n_fit == int(
            df_fold_cap["So_luot_fit_sau_dedup"].sum()
        )
        and n_reuse == int(
            df_model["So_luot_tai_su_dung_tiem_nang"].sum()
        )
        and n_new == int(
            df_model["So_luot_fit_moi_toi_thieu"].sum()
        )
        and n_reuse % 4 == 0,
        "Sai tong hop ke hoach ML"
    )

    if toan_bo:
        yeu_cau(
            len(df_fold_cap) == 35
            and n_fit == 268244
            and n_config == 491400
            and len(df_model_k) == 20
            and len(df_model) == 4
            and len(df_cap) == 7,
            "Sai tong hop toan bo"
        )

    cac_bang = {
        "ke_hoach_ml.csv": ke_hoach,
        "tong_hop_fold_cap.csv": df_fold_cap,
        "tong_hop_model_k.csv": df_model_k,
        "tong_hop_model.csv": df_model,
        "tong_hop_cap.csv": df_cap,
        "panel_tai_su_dung_tiem_nang.csv":
            ke_hoach.loc[ke_hoach["Trung_panel_9_2d"]]
    }

    cac_file = []

    for ten, df in cac_bang.items():
        file = thu_muc / ten
        luu_csv(df, file)
        cac_file.append(file)

    df_luu = doc_csv(thu_muc / "ke_hoach_ml.csv")

    yeu_cau(
        np.array_equal(
            df_luu["PanelID_9_2d"].astype(str).to_numpy(),
            ke_hoach["PanelID_9_2d"].to_numpy()
        )
        and np.array_equal(
            df_luu["SHA256_panel"].to_numpy(),
            ke_hoach["SHA256_panel"].to_numpy()
        ),
        "Sai PanelID FS hoac SHA256 sau khi luu"
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.3b.1",
        "Toan_bo": bool(toan_bo),
        "So_to_hop_fold_cap": len(df_fold_cap),
        "Danh_sach_model": CAC_MODEL,
        "Khao_sat_K": CAC_K,
        "So_cau_hinh_ML": n_config,
        "So_luot_fit_sau_dedup": n_fit,
        "So_panel_trung_9_2d": n_reuse // 4,
        "So_luot_tai_su_dung_tiem_nang": n_reuse,
        "So_luot_da_xac_nhan_tai_su_dung": 0,
        "So_luot_fit_moi_toi_thieu": n_new,
        "So_luot_fit_moi_toi_da": n_fit,
        "Uoc_luong_gio_fit_moi": float(
            df_model["Uoc_luong_gio"].sum()
        ),
        "Uoc_luong_gio_khong_tai_su_dung": float(
            df_model["Uoc_luong_gio_khong_tai_su_dung"].sum()
        ),
        "PanelID_FS_khong_trung": "",
        "Uoc_luong_chua_do_pilot": True,
        "So_luot_fit_ML_moi": 0,
        "Doc_genotype": False,
        "Thay_doi_panel": False,
        "Da_tuning": False,
        "Loai_bo_FS": False,
        "Loai_bo_model": False,
        "Su_dung_test": False,
        "Da_chon_cau_hinh_cuoi_cung": False,
        "SHA256_nguon": bam_file(
            [FILE_CP_AIM, FILE_CP_ML_FS] + cac_file_nguon
        ),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            Path(core.__file__).resolve(),
            Path(aim.__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_file(cac_file)
    }

    file_cp = thu_muc / "checkpoint.json"
    core.save_json(file_cp, cp)

    print(f"\nFold-Cap: {len(df_fold_cap)}/35")
    print(f"Cau hinh ML: {n_config:,}")
    print(f"Luot fit sau dedup: {n_fit:,}")
    print(f"Panel trung FS: {n_reuse // 4:,}")
    print(f"Luot tai su dung tiem nang: {n_reuse:,}")
    print(f"Luot fit moi toi thieu: {n_new:,}")
    print(f"Luot fit moi toi da: {n_fit:,}")

    print("\nUoc luong theo model:")
    print(
        df_model.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        "\nUoc luong tong gio:",
        f"{cp['Uoc_luong_gio_fit_moi']:.4f}"
    )

    print("Luot fit ML moi: 0")
    print("SHA256 checkpoint:", core.sha256_file(file_cp))


def doc_tham_so():
    parser = argparse.ArgumentParser(
        description="Lap ke hoach ML AIM"
    )

    parser.add_argument(
        "--fold",
        type=int,
        choices=core.FOLDS
    )

    parser.add_argument(
        "--cap",
        choices=core.CAPS
    )

    parser.add_argument(
        "--all",
        action="store_true"
    )

    args = parser.parse_args()

    if args.all:
        yeu_cau(
            args.fold is None and args.cap is None,
            "Khong ket hop --all voi --fold/--cap"
        )

        return core.FOLDS, core.CAPS, True

    yeu_cau(
        args.fold is not None and args.cap is not None,
        "Chi dinh --fold va --cap hoac --all"
    )

    return [args.fold], [args.cap], False


def main():
    bat_dau = time.perf_counter()

    folds, caps, toan_bo = doc_tham_so()
    cp_aim, cp_ml_fs = kiem_tra_dau_vao()

    cac_ke_hoach = []
    cac_dong = []
    cac_file_nguon = []

    for fold, cap in product(folds, caps):
        ke_hoach, dong, cac_file = lap_ke_hoach_fold_cap(
            fold,
            cap,
            cp_aim,
            cp_ml_fs
        )

        cac_ke_hoach.append(ke_hoach)
        cac_dong.append(dong)
        cac_file_nguon.extend(cac_file)

        print(
            f"Fold {fold}/{cap}: "
            f"{dong['So_panel_AIM']} panel; "
            f"{dong['So_panel_trung_FS']} trung FS; "
            f"{dong['So_luot_fit_moi_toi_thieu']} fit moi toi thieu",
            flush=True
        )

    ke_hoach = pd.concat(
        cac_ke_hoach,
        ignore_index=True
    )

    df_fold_cap = pd.DataFrame(cac_dong)

    if toan_bo:
        thu_muc = THU_MUC_RA / "tong_hop"
    else:
        thu_muc = THU_MUC_RA / f"fold{folds[0]}" / caps[0]

    luu_ket_qua(
        ke_hoach,
        df_fold_cap,
        cac_file_nguon,
        thu_muc,
        toan_bo
    )

    print(
        "Tong thoi gian:",
        f"{time.perf_counter() - bat_dau:.2f}s"
    )


if __name__ == "__main__":
    main()
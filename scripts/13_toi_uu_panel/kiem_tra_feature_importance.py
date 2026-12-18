"""
9.2f - Kiem tra Feature Importance bang 0.

1. So SNP co importance duong:

    N_duong = sum(I_j > 0)

2. So SNP co importance bang 0:

    N_0 = sum(I_j == 0)

3. So SNP importance duong trong panel:

    N_duong_panel = sum(I_j > 0, j thuoc S_K)

4. So SNP importance bang 0 trong panel:

    N_0_panel = sum(I_j == 0, j thuoc S_K)

5. Ty le importance duong:

    Ty_le_duong = 100 * N_duong_panel / K

6. Ty le importance bang 0:

    Ty_le_0 = 100 * N_0_panel / K

7. So SNP importance bang 0 ky vong:

    N_0_ky_vong = max(0, K - N_duong)

8. Kiem tra thu hang:

    Rank_j = 0: SNP khong duoc xep hang.

    Rank_j > 0: SNP duoc xep hang.

    S_K = {j: 1 <= Rank_j <= K}

9. Xu ly dong hang:

    Sap xep importance giam dan.

    Neu importance bang nhau:
        Sap xep VariantID tang dan.

10. Y nghia bien:

- I_j: Feature Importance cua SNP j.
- P: So SNP trong khong gian union.
- K: Kich thuoc panel.
- S_K: Tap SNP thuoc panel Top K.
- N_duong: So SNP co importance duong.
- N_0: So SNP duoc xep hang co importance bang 0.
- N_duong_panel: So SNP importance duong trong panel.
- N_0_panel: So SNP importance bang 0 trong panel.

11. Phuong phap:

- Kiem tra checkpoint 9.2c, 9.2d va 9.2e.
- Kiem tra SHA256 cua du lieu nguon.
- Doc diem_fs.npy va thu_hang_fs.npy.
- Doc danh sach SNP va phuong phap FS.
- Kiem tra DT_gini va ANOVA_XGB_gain.
- Kiem tra thu hang theo importance va VariantID.
- Doi chieu panel Top K voi panel da dung tai 9.2d.
- Kiem tra 35 Fold-Cap, 70 khong gian xep hang.
- Kiem tra 350 panel.
- Tong hop theo Cap, Phuong_phap va K.
- Luu bang CSV va checkpoint.

12. Gia dinh va gioi han:

- Importance bang 0 khong dong nghia SNP vo ich.
- ANOVA_XGB_gain chi xep hang toi da 10000 SNP.
- SNP ngoai khong gian XGB co diem -inf va hang 0.
- Khong tinh SNP ngoai khong gian XGB vao N_0.
- Khong doc genotype de phan tich.
- Khong tinh lai Feature Importance.
- Khong huan luyen ML.
- Khong su dung held-out Test.
- Khong thay doi panel da danh gia.
- Khong loai bo phuong phap FS.
- Khong ket luan anh huong nhan qua cua SNP diem 0.
- Chi kiem tra muc do phu thuoc vao xu ly dong hang.
"""

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

import phase9_core as core


ROOT = core.ROOT

THU_MUC_FS = (
    core.FS_ROOT / "diem_feature_selection"
)

THU_MUC_ML = (
    core.FS_ROOT / "danh_gia_feature_selection"
)

THU_MUC_PT = (
    core.FS_ROOT / "phan_tich_feature_selection"
)

THU_MUC_RA = (
    core.FS_ROOT / "kiem_tra_feature_importance"
)

FILE_CP_FS = (
    THU_MUC_FS / "tong_hop" / "checkpoint.json"
)

FILE_CP_ML = (
    THU_MUC_ML / "tong_hop" / "checkpoint.json"
)

FILE_CP_PT = (
    THU_MUC_PT / "checkpoint.json"
)

SHA_FS = (
    "2f79d653b6195e2dc368f796e121cc2b5"
    "1a2cb7ea29f5e80a88dfbb63ad58e75"
)

SHA_ML = (
    "42b9e7304a4ee6f372865d1fdd2b7f2cd"
    "687c2dc9c1bfc6c04694ca23b74da8c"
)

SHA_PT = (
    "0d0d6e783155bbaeb9e033f28f98d844e"
    "15364dac16e09cc08a4b639335afc9e"
)

CAC_FS = [
    "DT_gini",
    "ANOVA_XGB_gain"
]

CAC_K = [50, 100, 200, 500, 1000]

yeu_cau = core.yeu_cau


def doc_csv(file):

    return pd.read_csv(
        file,
        dtype={
            "Cap": str,
            "VariantID": str,
            "PanelID": str
        },
        encoding="utf-8-sig"
    )


def bam_file(cac_file):

    return {
        core.ten_file(file): core.sha256_file(file)
        for file in cac_file
    }


def doc_checkpoint():

    core.doc_khoa()

    core.kiem_tra_sha(FILE_CP_FS, SHA_FS)

    core.kiem_tra_sha(FILE_CP_ML, SHA_ML)

    core.kiem_tra_sha(FILE_CP_PT, SHA_PT)

    cp_fs = core.doc_json(FILE_CP_FS)

    cp_ml = core.doc_json(FILE_CP_ML)

    cp_pt = core.doc_json(FILE_CP_PT)

    for cp in [cp_fs, cp_ml, cp_pt]:

        yeu_cau(
            cp["Trang_thai"] == "DA_KIEM_CHUNG",
            "Checkpoint chua duoc kiem chung"
        )

        for ten in [
            "SHA256_script",
            "SHA256_dau_ra",
            "SHA256_nguon",
            "SHA256_checkpoint"
        ]:

            if ten in cp:

                core.kiem_tra_danh_sach_sha(
                    cp[ten]
                )

    yeu_cau(
        len(cp_fs["SHA256_checkpoint"]) == 35,
        "Thieu checkpoint FS"
    )

    yeu_cau(
        len(cp_ml["SHA256_checkpoint"]) == 35,
        "Thieu checkpoint ML"
    )

    yeu_cau(
        cp_ml["So_cau_hinh_ML"] == 9100
        and cp_ml["Su_dung_test"] is False,
        "Sai checkpoint ML"
    )

    yeu_cau(
        cp_pt["Buoc"] == "9.2e"
        and cp_pt["So_file_CSV"] == 17
        and cp_pt["Su_dung_test"] is False
        and cp_pt["So_luot_fit_ML_moi"] == 0,
        "Sai checkpoint phan tich FS"
    )

    return cp_fs, cp_ml, cp_pt


def doc_checkpoint_con(file, cp_cha, fold, cap):

    core.kiem_tra_file(
        file,
        cp_cha["SHA256_checkpoint"]
    )

    cp = core.doc_json(file)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and int(cp["Fold"]) == fold
        and str(cp["Cap"]) == cap,
        f"Sai checkpoint fold{fold}/{cap}"
    )

    for ten in [
        "SHA256_script",
        "SHA256_dau_ra",
        "SHA256_nguon"
    ]:

        if ten in cp:

            core.kiem_tra_danh_sach_sha(
                cp[ten]
            )

    return cp


def doc_du_lieu(fold, cap, cp_fs, cp_ml):

    thu_muc_fs = (
        THU_MUC_FS / f"fold{fold}" / cap
    )

    thu_muc_ml = (
        THU_MUC_ML / f"fold{fold}" / cap
    )

    cp_fs_con = doc_checkpoint_con(
        thu_muc_fs / "checkpoint.json",
        cp_fs,
        fold,
        cap
    )

    cp_ml_con = doc_checkpoint_con(
        thu_muc_ml / "checkpoint.json",
        cp_ml,
        fold,
        cap
    )

    yeu_cau(
        cp_ml_con["So_cau_hinh_ML"] == 260
        and cp_ml_con["Su_dung_test"] is False,
        "Sai checkpoint ML Fold-Cap"
    )

    cac_file_fs = [
        "diem_fs.npy",
        "thu_hang_fs.npy",
        "danh_sach_snp.csv",
        "phuong_phap_fs.csv"
    ]

    for ten in cac_file_fs:

        core.kiem_tra_file(
            thu_muc_fs / ten,
            cp_fs_con["SHA256_dau_ra"]
        )

    for ten in [
        "ke_hoach_panel.csv",
        "danh_sach_snp_panel.csv"
    ]:

        core.kiem_tra_file(
            thu_muc_ml / ten,
            cp_ml_con["SHA256_dau_ra"]
        )

    diem = np.load(
        thu_muc_fs / "diem_fs.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    hang = np.load(
        thu_muc_fs / "thu_hang_fs.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    snp = doc_csv(
        thu_muc_fs / "danh_sach_snp.csv"
    )

    pp = doc_csv(
        thu_muc_fs / "phuong_phap_fs.csv"
    )

    ke_hoach = doc_csv(
        thu_muc_ml / "ke_hoach_panel.csv"
    )

    panel = doc_csv(
        thu_muc_ml / "danh_sach_snp_panel.csv"
    )

    p = len(snp)

    yeu_cau(
        diem.shape == (13, p)
        and hang.shape == (13, p),
        "Sai kich thuoc mang FS"
    )

    yeu_cau(
        diem.dtype == np.float64
        and hang.dtype == np.uint32,
        "Sai dtype mang FS"
    )

    yeu_cau(
        np.array_equal(
            snp["Cot_FS"].to_numpy(),
            np.arange(p)
        ),
        "Sai thu tu Cot_FS"
    )

    yeu_cau(
        not snp["VariantID"].duplicated().any(),
        "Trung VariantID"
    )

    yeu_cau(
        len(pp) == 13
        and not pp["Phuong_phap"].duplicated().any()
        and set(pp["Dong_mang"]) == set(range(13)),
        "Sai bang phuong phap FS"
    )

    yeu_cau(
        len(ke_hoach) == 65
        and not ke_hoach.duplicated(
            ["Phuong_phap", "K"]
        ).any(),
        "Sai ke hoach panel"
    )

    for df in [pp, ke_hoach, panel]:

        yeu_cau(
            (df["Fold"] == fold).all()
            and (df["Cap"] == cap).all(),
            "Sai Fold-Cap trong du lieu"
        )

    return {
        "diem": diem,
        "hang": hang,
        "snp": snp,
        "pp": pp,
        "ke_hoach": ke_hoach,
        "panel": panel
    }


def kiem_tra_thu_hang(diem, hang, variant_id, pp):

    yeu_cau(
        not np.isnan(diem).any(),
        f"Co NaN: {pp}"
    )

    mask = hang > 0

    cot = np.flatnonzero(mask)

    n = len(cot)

    yeu_cau(
        np.array_equal(
            np.sort(hang[mask]),
            np.arange(
                1,
                n + 1,
                dtype=np.uint32
            )
        ),
        f"Sai day thu hang: {pp}"
    )

    yeu_cau(
        np.isfinite(diem[mask]).all()
        and (diem[mask] >= 0).all(),
        f"Importance khong hop le: {pp}"
    )

    if pp == "DT_gini":

        yeu_cau(
            n == len(diem),
            "DT_gini khong xep hang toan bo SNP"
        )

    elif pp == "ANOVA_XGB_gain":

        yeu_cau(
            n == min(10000, len(diem)),
            "Sai so SNP XGB duoc xep hang"
        )

        yeu_cau(
            np.isneginf(diem[~mask]).all(),
            "Sai diem SNP ngoai khong gian XGB"
        )

    thu_tu_thuc_te = cot[
        np.argsort(hang[cot])
    ]

    thu_tu_ky_vong = cot[
        np.lexsort(
            (
                variant_id[cot],
                -diem[cot]
            )
        )
    ]

    yeu_cau(
        np.array_equal(
            thu_tu_thuc_te,
            thu_tu_ky_vong
        ),
        f"Sai quy tac xep hang: {pp}"
    )

    return thu_tu_thuc_te


def kiem_tra_panel(
    du_lieu,
    pp,
    k,
    thu_tu
):

    ke_hoach = du_lieu["ke_hoach"]

    panel = du_lieu["panel"]

    snp = du_lieu["snp"]

    dong = ke_hoach.loc[
        (ke_hoach["Phuong_phap"] == pp)
        & (ke_hoach["K"] == k)
    ]

    yeu_cau(
        len(dong) == 1,
        f"Khong tim thay panel {pp}/{k}"
    )

    dong = dong.iloc[0]

    panel_id = dong["PanelID"]

    df = panel.loc[
        panel["PanelID"] == panel_id
    ].sort_values("Cot_model")

    yeu_cau(
        len(df) == k
        and (df["K"] == k).all(),
        f"Sai kich thuoc panel {panel_id}"
    )

    yeu_cau(
        np.array_equal(
            df["Cot_model"].to_numpy(),
            np.arange(k)
        ),
        f"Sai Cot_model: {panel_id}"
    )

    cot = df["Cot_FS"].to_numpy(
        dtype=np.int64
    )

    yeu_cau(
        len(np.unique(cot)) == k
        and (cot >= 0).all()
        and (cot < len(snp)).all(),
        f"Sai Cot_FS: {panel_id}"
    )

    yeu_cau(
        np.array_equal(
            np.sort(cot),
            np.sort(thu_tu[:k])
        ),
        f"Panel khong khop Top K: {panel_id}"
    )

    variant_id = snp["VariantID"].to_numpy()

    yeu_cau(
        np.array_equal(
            df["VariantID"].to_numpy(),
            variant_id[cot]
        ),
        f"Sai VariantID: {panel_id}"
    )

    yeu_cau(
        (
            df["SHA256_panel"]
            == dong["SHA256_panel"]
        ).all(),
        f"Sai SHA256 panel: {panel_id}"
    )

    return cot, panel_id


def phan_tich_fold_cap(
    fold,
    cap,
    cp_fs,
    cp_ml
):

    du_lieu = doc_du_lieu(
        fold,
        cap,
        cp_fs,
        cp_ml
    )

    variant_id = du_lieu[
        "snp"
    ]["VariantID"].to_numpy(dtype=str)

    cac_khong_gian = []

    cac_panel = []

    cac_snp_0 = []

    for pp in CAC_FS:

        dong = du_lieu["pp"].loc[
            du_lieu["pp"]["Phuong_phap"] == pp
        ]

        yeu_cau(
            len(dong) == 1,
            f"Khong tim thay FS: {pp}"
        )

        dong = dong.iloc[0]

        i = int(dong["Dong_mang"])

        diem = du_lieu["diem"][i]

        hang = du_lieu["hang"][i]

        thu_tu = kiem_tra_thu_hang(
            diem,
            hang,
            variant_id,
            pp
        )

        mask = hang > 0

        n_duong = int(
            np.count_nonzero(
                mask & (diem > 0)
            )
        )

        n_0 = int(
            np.count_nonzero(
                mask & (diem == 0)
            )
        )

        n_xep_hang = int(
            np.count_nonzero(mask)
        )

        n_khong_xep_hang = (
            len(diem) - n_xep_hang
        )

        yeu_cau(
            n_duong + n_0 == n_xep_hang,
            "Sai tong importance"
        )

        yeu_cau(
            n_duong == int(dong["So_diem_duong"])
            and n_0 == int(dong["So_diem_0"])
            and n_xep_hang
            == int(dong["So_SNP_xep_hang"])
            and n_khong_xep_hang
            == int(dong["So_SNP_khong_xep_hang"]),
            f"Sai thong ke FS nguon: {pp}"
        )

        cac_khong_gian.append({
            "Fold": fold,
            "Cap": cap,
            "Phuong_phap": pp,
            "So_SNP_union": len(diem),
            "So_SNP_xep_hang": n_xep_hang,
            "So_SNP_khong_xep_hang":
                n_khong_xep_hang,
            "So_SNP_diem_duong": n_duong,
            "So_SNP_diem_0": n_0,
            "Ty_le_diem_duong_pct":
                100 * n_duong / n_xep_hang
        })

        for k in CAC_K:

            cot, panel_id = kiem_tra_panel(
                du_lieu,
                pp,
                k,
                thu_tu
            )

            diem_panel = diem[cot]

            n_duong_panel = int(
                np.count_nonzero(
                    diem_panel > 0
                )
            )

            n_0_panel = int(
                np.count_nonzero(
                    diem_panel == 0
                )
            )

            n_0_ky_vong = max(
                0,
                k - n_duong
            )

            yeu_cau(
                n_duong_panel + n_0_panel == k,
                "Sai tong SNP panel"
            )

            yeu_cau(
                n_0_panel == n_0_ky_vong,
                "Sai so SNP importance bang 0"
            )

            diem_nguong = float(
                diem[thu_tu[k - 1]]
            )

            n_dong_hang = int(
                np.count_nonzero(
                    mask
                    & (diem == diem_nguong)
                )
            )

            n_dong_hang_da_chon = int(
                np.count_nonzero(
                    diem_panel == diem_nguong
                )
            )

            cat_nhom_dong_hang = (
                n_dong_hang_da_chon
                < n_dong_hang
            )

            cac_panel.append({
                "Fold": fold,
                "Cap": cap,
                "Phuong_phap": pp,
                "K": k,
                "PanelID": panel_id,
                "So_SNP_diem_duong":
                    n_duong_panel,
                "So_SNP_diem_0":
                    n_0_panel,
                "Ty_le_diem_duong_pct":
                    100 * n_duong_panel / k,
                "Ty_le_diem_0_pct":
                    100 * n_0_panel / k,
                "Diem_nguong_TopK":
                    diem_nguong,
                "So_SNP_dong_hang_tai_nguong":
                    n_dong_hang,
                "So_SNP_dong_hang_da_chon":
                    n_dong_hang_da_chon,
                "Cat_nhom_dong_hang":
                    bool(cat_nhom_dong_hang),
                "Co_SNP_diem_0":
                    bool(n_0_panel > 0)
            })

            cot_0 = cot[
                diem_panel == 0
            ]

            for j in cot_0:

                cac_snp_0.append({
                    "Fold": fold,
                    "Cap": cap,
                    "Phuong_phap": pp,
                    "K": k,
                    "PanelID": panel_id,
                    "Cot_FS": int(j),
                    "VariantID": variant_id[j],
                    "Thu_hang": int(hang[j]),
                    "Importance": 0.0
                })

    return (
        cac_khong_gian,
        cac_panel,
        cac_snp_0
    )


def tong_hop_panel(df, khoa):

    df = df.copy()

    df["Co_SNP_diem_0"] = (
        df["Co_SNP_diem_0"].astype(int)
    )

    df["Cat_nhom_dong_hang"] = (
        df["Cat_nhom_dong_hang"].astype(int)
    )

    df_ra = df.groupby(
        khoa,
        as_index=False
    ).agg(
        So_panel=("Fold", "size"),

        So_panel_co_diem_0=(
            "Co_SNP_diem_0", "sum"
        ),

        So_panel_cat_dong_hang=(
            "Cat_nhom_dong_hang", "sum"
        ),

        SNP_duong_mean=(
            "So_SNP_diem_duong", "mean"
        ),

        SNP_duong_min=(
            "So_SNP_diem_duong", "min"
        ),

        SNP_duong_max=(
            "So_SNP_diem_duong", "max"
        ),

        SNP_0_mean=(
            "So_SNP_diem_0", "mean"
        ),

        SNP_0_min=(
            "So_SNP_diem_0", "min"
        ),

        SNP_0_max=(
            "So_SNP_diem_0", "max"
        ),

        Ty_le_diem_duong_mean_pct=(
            "Ty_le_diem_duong_pct", "mean"
        ),

        Ty_le_diem_duong_min_pct=(
            "Ty_le_diem_duong_pct", "min"
        ),

        Ty_le_diem_0_mean_pct=(
            "Ty_le_diem_0_pct", "mean"
        ),

        Ty_le_diem_0_max_pct=(
            "Ty_le_diem_0_pct", "max"
        )
    )

    return df_ra


def tong_hop_khong_gian(df):

    return df.groupby(
        ["Cap", "Phuong_phap"],
        as_index=False
    ).agg(
        So_fold=("Fold", "nunique"),

        SNP_duong_mean=(
            "So_SNP_diem_duong", "mean"
        ),

        SNP_duong_std=(
            "So_SNP_diem_duong", "std"
        ),

        SNP_duong_min=(
            "So_SNP_diem_duong", "min"
        ),

        SNP_duong_max=(
            "So_SNP_diem_duong", "max"
        ),

        SNP_0_mean=(
            "So_SNP_diem_0", "mean"
        ),

        Ty_le_diem_duong_mean_pct=(
            "Ty_le_diem_duong_pct", "mean"
        )
    )


def doi_chieu_hieu_nang(df_panel):

    file = (
        THU_MUC_ML
        / "tong_hop"
        / "metrics_9100_cau_hinh.csv"
    )

    df_ml = doc_csv(file)

    df_ml = df_ml.loc[
        df_ml["Phuong_phap"].isin(CAC_FS)
    ].copy()

    khoa = [
        "Fold",
        "Cap",
        "Phuong_phap",
        "K"
    ]

    yeu_cau(
        len(df_ml) == 1400,
        "Sai so cau hinh ML can doi chieu"
    )

    df_ra = df_ml[
        khoa + [
            "Model",
            "PanelID",
            "Macro_F1"
        ]
    ].merge(
        df_panel,
        on=khoa,
        how="left",
        validate="many_to_one",
        suffixes=("_ML", "_FS")
    )

    yeu_cau(
        len(df_ra) == 1400
        and not df_ra[
            "So_SNP_diem_0"
        ].isna().any(),
        "Sai anh xa importance va ML"
    )

    yeu_cau(
        (
            df_ra["PanelID_ML"]
            == df_ra["PanelID_FS"]
        ).all(),
        "PanelID ML khong khop"
    )

    df_ra = df_ra.drop(
        columns=["PanelID_FS"]
    ).rename(
        columns={"PanelID_ML": "PanelID"}
    )

    return df_ra


def luu_ket_qua(
    cac_bang,
    cp_fs,
    cp_ml,
    cp_pt
):

    core.ensure_dir(THU_MUC_RA)

    cac_file = []

    so_dong = {}

    for ten, df in cac_bang.items():

        file = THU_MUC_RA / ten

        df.to_csv(
            file,
            index=False,
            encoding="utf-8-sig"
        )

        df_luu = doc_csv(file)

        yeu_cau(
            df_luu.shape == df.shape
            and df_luu.columns.tolist()
            == df.columns.tolist(),
            f"Sai bang da luu: {ten}"
        )

        cac_file.append(file)

        so_dong[ten] = len(df)

    sha_nguon = bam_file([
        FILE_CP_FS,
        FILE_CP_ML,
        FILE_CP_PT
    ])

    for cp in [cp_fs, cp_ml, cp_pt]:

        for ten in [
            "SHA256_dau_ra",
            "SHA256_checkpoint"
        ]:

            if ten in cp:

                sha_nguon.update(cp[ten])

    df_panel = cac_bang[
        "importance_theo_panel.csv"
    ]

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2f",
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_fold_cap": 35,
        "Danh_sach_FS": CAC_FS,
        "Khao_sat_K": CAC_K,
        "So_khong_gian_xep_hang": 70,
        "So_panel_kiem_tra": 350,
        "So_cau_hinh_ML_doi_chieu": 1400,
        "So_panel_co_diem_0": int(
            df_panel["Co_SNP_diem_0"].sum()
        ),
        "So_luot_SNP_diem_0_trong_panel": int(
            df_panel["So_SNP_diem_0"].sum()
        ),
        "So_file_CSV": len(cac_file),
        "So_dong_tung_bang": so_dong,
        "So_luot_fit_ML_moi": 0,
        "Tinh_lai_FS": False,
        "Doc_genotype": False,
        "Su_dung_test": False,
        "Thay_doi_panel": False,
        "Loai_bo_FS": False,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": bam_file([
            Path(__file__).resolve(),
            Path(core.__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_file(cac_file)
    }

    file_cp = THU_MUC_RA / "checkpoint.json"

    core.save_json(file_cp, cp)

    return file_cp


def main():

    cp_fs, cp_ml, cp_pt = doc_checkpoint()

    file_cp_cu = THU_MUC_RA / "checkpoint.json"

    if file_cp_cu.exists():

        cp = core.doc_json(file_cp_cu)

        yeu_cau(
            cp["Trang_thai"] == "DA_KIEM_CHUNG"
            and cp["Buoc"] == "9.2f",
            "Sai checkpoint 9.2f"
        )

        for ten in [
            "SHA256_nguon",
            "SHA256_script",
            "SHA256_dau_ra"
        ]:

            core.kiem_tra_danh_sach_sha(
                cp[ten]
            )

        print("Checkpoint 9.2f: OK")

        return

    cac_khong_gian = []

    cac_panel = []

    cac_snp_0 = []

    for fold, cap in product(
        core.FOLDS,
        core.CAPS
    ):

        kg, panel, snp_0 = phan_tich_fold_cap(
            fold,
            cap,
            cp_fs,
            cp_ml
        )

        cac_khong_gian.extend(kg)

        cac_panel.extend(panel)

        cac_snp_0.extend(snp_0)

    df_kg = pd.DataFrame(
        cac_khong_gian
    )

    df_panel = pd.DataFrame(
        cac_panel
    )

    df_snp_0 = pd.DataFrame(
        cac_snp_0,
        columns=[
            "Fold",
            "Cap",
            "Phuong_phap",
            "K",
            "PanelID",
            "Cot_FS",
            "VariantID",
            "Thu_hang",
            "Importance"
        ]
    )

    yeu_cau(
        len(df_kg) == 70
        and not df_kg.duplicated([
            "Fold",
            "Cap",
            "Phuong_phap"
        ]).any(),
        "Sai khong gian xep hang"
    )

    yeu_cau(
        len(df_panel) == 350
        and not df_panel.duplicated([
            "Fold",
            "Cap",
            "Phuong_phap",
            "K"
        ]).any(),
        "Sai so panel"
    )

    yeu_cau(
        len(df_snp_0)
        == int(df_panel["So_SNP_diem_0"].sum()),
        "Sai danh sach SNP importance bang 0"
    )

    df_kg_cap = tong_hop_khong_gian(
        df_kg
    )

    df_panel_cap = tong_hop_panel(
        df_panel,
        ["Cap", "Phuong_phap", "K"]
    )

    df_panel_chung = tong_hop_panel(
        df_panel,
        ["Phuong_phap", "K"]
    )

    df_ml = doi_chieu_hieu_nang(
        df_panel
    )

    yeu_cau(
        len(df_kg_cap) == 14
        and len(df_panel_cap) == 70
        and len(df_panel_chung) == 10
        and len(df_ml) == 1400,
        "Sai so dong tong hop"
    )

    yeu_cau(
        (df_kg_cap["So_fold"] == 5).all()
        and (df_panel_cap["So_panel"] == 5).all()
        and (df_panel_chung["So_panel"] == 35).all(),
        "Sai so Fold-Cap tong hop"
    )

    cac_bang = {
        "importance_khong_gian.csv":
            df_kg,

        "importance_theo_panel.csv":
            df_panel,

        "danh_sach_snp_importance_0.csv":
            df_snp_0,

        "tong_hop_importance_theo_cap.csv":
            df_kg_cap,

        "tong_hop_panel_theo_cap.csv":
            df_panel_cap,

        "tong_hop_panel_7_cap.csv":
            df_panel_chung,

        "importance_va_hieu_nang_ML.csv":
            df_ml
    }

    file_cp = luu_ket_qua(
        cac_bang,
        cp_fs,
        cp_ml,
        cp_pt
    )

    print("Fold-Cap: 35/35")

    print("Khong gian xep hang: 70/70")

    print("Panel doi chieu: 350/350")

    print("Cau hinh ML doi chieu: 1400/1400")

    print("\nSo SNP importance duong theo cap:")

    print(
        df_kg_cap[[
            "Cap",
            "Phuong_phap",
            "SNP_duong_mean",
            "SNP_duong_min",
            "SNP_duong_max"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print("\nImportance trong panel:")

    print(
        df_panel_chung[[
            "Phuong_phap",
            "K",
            "So_panel",
            "So_panel_co_diem_0",
            "SNP_duong_mean",
            "SNP_0_mean",
            "SNP_0_max",
            "Ty_le_diem_duong_mean_pct"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nChi tiet panel K1000:")

    print(
        df_panel_cap.loc[
            df_panel_cap["K"] == 1000,
            [
                "Cap",
                "Phuong_phap",
                "So_panel_co_diem_0",
                "SNP_duong_mean",
                "SNP_0_mean",
                "SNP_0_max"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

    print(
        "\nPanel co importance bang 0:",
        f"{int(df_panel['Co_SNP_diem_0'].sum())}/350"
    )

    print(
        "Tong luot SNP importance bang 0:",
        f"{len(df_snp_0):,}"
    )

    print("So bang CSV: 7")

    print("Luot fit ML moi: 0")

    print(
        "SHA256 checkpoint:",
        core.sha256_file(file_cp)
    )


if __name__ == "__main__":
    main()
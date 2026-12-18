"""
9.3a - Chuan bi panel so sanh AIM.

1. Khong gian ung vien:

    U = Union(C_a), a = 1,...,54

- U: Hop 54 tap SNP ung vien sau LD.
- C_a: Tap SNP cua cau hinh AIM a.

2. Tap SNP hop le:

    E(a,s) = {j thuoc C_a: r_s(j) > 0}

- a: Cau hinh AIM.
- s: Phuong phap Feature Selection.
- j: Cot_FS cua SNP.
- r_s(j): Thu hang FS tu 9.2c.2.
- Rank 0: SNP khong duoc xep hang.

3. Chon panel:

    S(a,s,K) = TopK(E(a,s), r_s)

Dieu kien kha thi:

    |E(a,s)| >= K

Neu khong thoa man:
- Trang_thai = KHONG_DU_SNP.
- PanelID = -1.
- Khong giam K.
- Khong bo sung SNP ngoai tap hop le.

4. Tap SNP sau LD:

    C_a = {j: 1 <= r_a(j) <= N_a}

- r_a(j): Thu hang AIM.
- N_a: So_SNP_giu.
- Top_rieng la tien to cua Union.

5. Feature Importance:

    N_duong = sum(I_j > 0)
    N_0 = K - N_duong
    Ty_le_duong = 100 * N_duong / K

- I_j: Importance cua DT_gini hoac ANOVA_XGB_gain.
- Khong tu dong loai SNP importance bang 0.
- Gia tri -1: Khong ap dung.

6. Dedup panel:

    H(S) = SHA256(sort(S).astype("<u4").tobytes())

- Cung tap SNP trong cung Fold-Cap:
  dung chung PanelID.
- Kiem tra mang cot khi trung SHA256.

7. So sanh AIM:

    AIM = {GST, In, MI}

Moi nhom co cung Fold, Cap, Top_pct,
Cua_so_kb, Nguong_r2, Chien_luoc, FS, K.

Nhom day du khi ca ba AIM deu kha thi.

8. Khong gian khao sat:

    N_panel = 54 * 13 * 5 = 3510
    N_nhom = 18 * 13 * 5 = 1170

    N_panel_toan_bo = 35 * 3510 = 122850
    N_nhom_toan_bo = 35 * 1170 = 40950

    N_ML_ly_thuyet = 122850 * 4 = 491400

- 11 FS, trong do Random co 3 seed.
- 13 luot FS.
- K = 50, 100, 200, 500, 1000.

9. Cau hinh moc:

    FS = ANOVA_XGB_gain
    K = 500

Chi la cau hinh tham chieu,
khong phai cau hinh toi uu cuoi cung.

10. Luu panel:

    Panel_i = cols[offsets[i]:offsets[i+1]]

- offsets: int64.
- cols: int32.
- Cot_FS tham chieu SNP cua 9.2c.2.

11. Phuong phap:

- Kiem tra khoa du lieu va checkpoint.
- Doc truc tiep danh_sach_ung_vien.csv.
- Kiem tra SHA256 cua bang ung vien.
- Doi chieu anh xa SNP va thu hang FS.
- Tao 3510 cau hinh moi Fold-Cap.
- Ghi nhan cau hinh khong kha thi.
- Dedup panel.
- Doi chieu panel da luu voi Top K tu nguon.
- Tong hop khi du 35 Fold-Cap.

12. Gia dinh:

- FS duoc hoc tren union 54 tap ung vien.
- Giu co dinh thu hang FS tu 9.2c.2.
- Khong fit lai DT/XGB tren tung tap AIM.
- Khong tinh lai AIM, MAC, LD hoac FS.
- Khong doc genotype.
- Khong huan luyen ML.
- Khong su dung held-out Test.
- Khong loai bo FS hay model.
- Khong chon cau hinh cuoi cung.
- Development CV khong phai danh gia doc lap.
"""

import argparse
import hashlib
import time

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import phase9_core as core


THU_MUC_RA = (
    core.PHASE9 / "02_so_sanh_aim"
)

THU_MUC_FS = (
    core.FS_ROOT / "diem_feature_selection"
)

FILE_CP_FS = (
    THU_MUC_FS / "tong_hop/checkpoint.json"
)

FILE_CP_TRUOC = (
    core.FS_ROOT
    / "kiem_tra_feature_importance/checkpoint.json"
)

SHA_FS = (
    "2f79d653b6195e2dc368f796e121cc2b51"
    "a2cb7ea29f5e80a88dfbb63ad58e75"
)

SHA_TRUOC = (
    "f9cd94260bf136b0132282df68f00f8733"
    "e5fca83d10e2efb9f2a0a52650f4c6"
)

CAC_AIM = ["GST", "In", "MI"]

CAC_TOP = [0.1, 0.5, 1.0]

CAC_LD = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

CAC_CHIEN_LUOC = [
    "Union",
    "Top_rieng"
]

CAC_FS = [
    "AIM_GST",
    "AIM_In",
    "AIM_MI",
    "AIM_RankAvg",
    "AIM_NormMean",
    "ANOVA_F",
    "Chi2",
    "MAC",
    "Random_42",
    "Random_123",
    "Random_2026",
    "DT_gini",
    "ANOVA_XGB_gain"
]

CAC_K = [50, 100, 200, 500, 1000]

CAC_FS_IMPORTANCE = [
    "DT_gini",
    "ANOVA_XGB_gain"
]

FS_MOC = "ANOVA_XGB_gain"

K_MOC = 500

KHOA_NHOM = [
    "Fold",
    "Cap",
    "Top_pct",
    "Cua_so_kb",
    "Nguong_r2",
    "Chien_luoc"
]

KHOA_CAU_HINH = (
    KHOA_NHOM + ["AIM", "FS", "K"]
)

FILE_SCRIPT = Path(__file__).resolve()

FILE_CORE = Path(core.__file__).resolve()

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


def luu_csv(df, file):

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
        f"Sai bang da luu: {file}"
    )


def bam_file(cac_file):

    return {
        core.ten_file(file):
            core.sha256_file(file)
        for file in cac_file
    }


def bam_panel(cot):

    return hashlib.sha256(
        np.asarray(
            cot,
            dtype="<u4"
        ).tobytes()
    ).hexdigest()


def thu_muc_fold_cap(fold, cap):

    return (
        THU_MUC_RA / f"fold{fold}" / cap
    )


def kiem_tra_checkpoint(
    file,
    buoc=None,
    fold=None,
    cap=None
):

    cp = core.doc_json(file)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        f"Checkpoint chua kiem chung: {file}"
    )

    if buoc is not None:

        yeu_cau(
            cp["Buoc"] == buoc,
            f"Sai buoc: {file}"
        )

    if fold is not None:

        yeu_cau(
            int(cp["Fold"]) == fold,
            f"Sai Fold: {file}"
        )

    if cap is not None:

        yeu_cau(
            str(cp["Cap"]) == cap,
            f"Sai Cap: {file}"
        )

    if "Su_dung_test" in cp:

        yeu_cau(
            cp["Su_dung_test"] is False,
            f"Checkpoint su dung Test: {file}"
        )

    for ten in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra",
        "SHA256_checkpoint"
    ]:

        if ten in cp:

            core.kiem_tra_danh_sach_sha(
                cp[ten]
            )

    return cp


def kiem_tra_dau_vao():

    cac_khoa = core.doc_khoa()

    core.kiem_tra_sha(
        FILE_CP_TRUOC,
        SHA_TRUOC
    )

    cp_truoc = kiem_tra_checkpoint(
        FILE_CP_TRUOC,
        buoc="9.2f"
    )

    yeu_cau(
        cp_truoc["So_panel_kiem_tra"] == 350
        and cp_truoc["So_khong_gian_xep_hang"] == 70
        and cp_truoc["Su_dung_test"] is False
        and cp_truoc["Thay_doi_panel"] is False,
        "Sai checkpoint 9.2f"
    )

    core.kiem_tra_sha(
        FILE_CP_FS,
        SHA_FS
    )

    cp_fs = kiem_tra_checkpoint(
        FILE_CP_FS
    )

    yeu_cau(
        len(cp_fs["SHA256_checkpoint"]) == 35,
        "Thieu checkpoint FS"
    )

    core.load_cv()

    return cac_khoa, cp_fs


def doc_file_da_khoa(thu_muc, ten, cp):

    file = thu_muc / ten

    core.kiem_tra_file(
        file,
        cp["SHA256_dau_ra"]
    )

    return file


def kiem_tra_cau_hinh_aim(cfg, fold, cap):

    khoa = KHOA_NHOM + ["Phuong_phap"]

    yeu_cau(
        len(cfg) == 54
        and not cfg.duplicated(khoa).any(),
        "Sai 54 cau hinh AIM"
    )

    thuc_te = set(
        cfg[khoa].itertuples(
            index=False,
            name=None
        )
    )

    ky_vong = {
        (
            fold,
            cap,
            top,
            cua_so,
            r2,
            chien_luoc,
            aim
        )
        for top, ld, chien_luoc, aim
        in product(
            CAC_TOP,
            CAC_LD,
            CAC_CHIEN_LUOC,
            CAC_AIM
        )
        for cua_so, r2 in [ld]
    }

    yeu_cau(
        thuc_te == ky_vong,
        "Thieu cau hinh AIM"
    )

    khoa_hang = [
        "Top_pct",
        "Phuong_phap",
        "Cua_so_kb",
        "Nguong_r2"
    ]

    yeu_cau(
        cfg.groupby(
            khoa_hang
        )["Dong_mang"].nunique().eq(1).all()
        and set(cfg["Dong_mang"]) == set(range(27))
        and cfg.groupby(
            "Dong_mang"
        ).size().eq(2).all(),
        "Sai anh xa 27 mang thu hang AIM"
    )

    yeu_cau(
        len(cfg.groupby(KHOA_NHOM)) == 18
        and cfg.groupby(
            KHOA_NHOM
        ).size().eq(3).all(),
        "Thieu bo ba AIM"
    )


def doc_du_lieu_aim(fold, cap, khoa_aim):

    thu_muc = (
        core.PANEL_ROOT / f"fold{fold}" / cap
    )

    file_cp = thu_muc / "checkpoint.json"

    core.kiem_tra_sha(
        file_cp,
        core.tim_sha(
            khoa_aim,
            core.ten_file(file_cp)
        )
    )

    cp = kiem_tra_checkpoint(
        file_cp,
        fold=fold,
        cap=cap
    )

    yeu_cau(
        cp["So_cau_hinh_panel"] == 54
        and cp["So_mang_thu_hang"] == 27
        and cp["Top_rieng_la_phan_dau_union"] is True
        and cp["Hang_0_la_SNP_khong_giu"] is True,
        "Sai checkpoint panel AIM"
    )

    file_hang = doc_file_da_khoa(
        thu_muc,
        "thu_hang_panel.npy",
        cp
    )

    file_cfg = doc_file_da_khoa(
        thu_muc,
        "cau_hinh_panel.csv",
        cp
    )

    # Doc dung bang ung vien toan genome.
    # Khong tim file theo schema nua.

    file_snp = doc_file_da_khoa(
        thu_muc,
        "danh_sach_ung_vien.csv",
        cp
    )

    snp = doc_csv(file_snp)

    cfg = doc_csv(file_cfg)

    hang = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    cac_cot = {
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC",
        "Muc_top_GST",
        "Muc_top_In",
        "Muc_top_MI"
    }

    yeu_cau(
        cac_cot.issubset(snp.columns),
        "Thieu cot bang SNP ung vien"
    )

    yeu_cau(
        len(snp) == cp["So_SNP_ung_vien"]
        and not snp["VariantID"].duplicated().any()
        and hang.shape == (27, len(snp))
        and hang.dtype == np.uint32,
        "Sai bang ung vien hoac thu hang AIM"
    )

    kiem_tra_cau_hinh_aim(
        cfg,
        fold,
        cap
    )

    return {
        "snp": snp,
        "cfg": cfg,
        "hang": hang,
        "cac_file": [
            file_cp,
            file_snp,
            file_cfg,
            file_hang
        ]
    }


def doc_du_lieu_fs(fold, cap, cp_fs):

    thu_muc = (
        THU_MUC_FS / f"fold{fold}" / cap
    )

    file_cp = thu_muc / "checkpoint.json"

    core.kiem_tra_file(
        file_cp,
        cp_fs["SHA256_checkpoint"]
    )

    cp = kiem_tra_checkpoint(
        file_cp,
        fold=fold,
        cap=cap
    )

    file_diem = doc_file_da_khoa(
        thu_muc,
        "diem_fs.npy",
        cp
    )

    file_hang = doc_file_da_khoa(
        thu_muc,
        "thu_hang_fs.npy",
        cp
    )

    file_snp = doc_file_da_khoa(
        thu_muc,
        "danh_sach_snp.csv",
        cp
    )

    file_pp = doc_file_da_khoa(
        thu_muc,
        "phuong_phap_fs.csv",
        cp
    )

    diem = np.load(
        file_diem,
        mmap_mode="r",
        allow_pickle=False
    )

    hang = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    snp = doc_csv(file_snp)

    pp = doc_csv(file_pp).sort_values(
        "Dong_mang"
    )

    metadata = core.doc_anh_xa(
        fold,
        cap
    )

    yeu_cau(
        len(snp) == len(metadata)
        and np.array_equal(
            snp["Cot_FS"].to_numpy(),
            np.arange(len(snp))
        ),
        "Sai Cot_FS"
    )

    for cot in metadata.columns:

        yeu_cau(
            np.array_equal(
                snp[cot].to_numpy(),
                metadata[cot].to_numpy()
            ),
            f"Sai metadata FS: {cot}"
        )

    yeu_cau(
        diem.shape == hang.shape
        and hang.shape == (13, len(snp))
        and diem.dtype == np.float64
        and hang.dtype == np.uint32,
        "Sai mang FS"
    )

    yeu_cau(
        pp["Phuong_phap"].tolist() == CAC_FS
        and pp["Dong_mang"].tolist()
        == list(range(13))
        and (pp["Fold"] == fold).all()
        and (pp["Cap"] == cap).all(),
        "Sai thu tu FS"
    )

    for i, fs in enumerate(CAC_FS):

        mask = hang[i] > 0

        n = int(mask.sum())

        n_ky_vong = (
            min(10000, len(snp))
            if fs == "ANOVA_XGB_gain"
            else len(snp)
        )

        yeu_cau(
            n == n_ky_vong
            and np.array_equal(
                np.sort(hang[i, mask]),
                np.arange(
                    1,
                    n + 1,
                    dtype=np.uint32
                )
            ),
            f"Sai thu hang FS: {fs}"
        )

        yeu_cau(
            not np.isnan(diem[i]).any(),
            f"Co NaN trong FS: {fs}"
        )

        if fs == "ANOVA_XGB_gain":

            yeu_cau(
                np.isneginf(
                    diem[i, ~mask]
                ).all(),
                "Sai SNP ngoai khong gian XGB"
            )

        if fs in CAC_FS_IMPORTANCE:

            yeu_cau(
                np.isfinite(
                    diem[i, mask]
                ).all()
                and (
                    diem[i, mask] >= 0
                ).all(),
                f"Importance khong hop le: {fs}"
            )

    file_anh_xa = (
        core.BAO_PHU
        / f"fold{fold}"
        / cap
        / "anh_xa_genotype.csv"
    )

    return {
        "metadata": metadata,
        "diem": diem,
        "hang": hang,
        "cac_file": [
            file_cp,
            file_diem,
            file_hang,
            file_snp,
            file_pp,
            file_anh_xa
        ]
    }


def kiem_tra_anh_xa(snp_aim, metadata):

    ix = metadata[
        "Dong_ung_vien"
    ].to_numpy(dtype=np.int64)

    yeu_cau(
        len(ix) > 0
        and (ix >= 0).all()
        and (ix < len(snp_aim)).all()
        and len(np.unique(ix)) == len(ix),
        "Sai Dong_ung_vien"
    )

    for cot in [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC"
    ]:

        yeu_cau(
            np.array_equal(
                snp_aim[cot].to_numpy()[ix],
                metadata[cot].to_numpy()
            ),
            f"Sai anh xa SNP: {cot}"
        )

    return ix


def tao_mask_aim(row, du_lieu_aim, ix):

    dong = int(row.Dong_mang)

    n = int(row.So_SNP_giu)

    hang_day_du = du_lieu_aim["hang"][dong]

    hang = hang_day_du[ix]

    mask = (
        (hang > 0)
        & (hang <= n)
    )

    yeu_cau(
        int(mask.sum()) == n
        and np.array_equal(
            np.sort(hang[mask]),
            np.arange(
                1,
                n + 1,
                dtype=np.uint32
            )
        ),
        "Sai tien to thu hang AIM"
    )

    if row.Chien_luoc == "Union":

        yeu_cau(
            int((hang_day_du > 0).sum()) == n,
            "Sai so SNP Union"
        )

    if row.Chien_luoc == "Top_rieng":

        muc_top = du_lieu_aim["snp"][
            "Muc_top_" + row.Phuong_phap
        ].to_numpy()[ix]

        nguong = int(
            round(row.Top_pct * 10)
        )

        ky_vong = (
            (hang > 0)
            & (muc_top > 0)
            & (muc_top <= nguong)
        )

        yeu_cau(
            np.array_equal(mask, ky_vong),
            "Sai tap Top_rieng"
        )

    return mask


def xep_hang_trong_tap(hang_fs, mask):

    cot = np.flatnonzero(
        mask & (hang_fs > 0)
    )

    n = len(cot)

    k_max = min(n, max(CAC_K))

    if k_max == 0:

        return cot, n

    if n > k_max:

        ix = np.argpartition(
            hang_fs[cot],
            k_max - 1
        )[:k_max]

        cot = cot[ix]

    cot = cot[
        np.argsort(hang_fs[cot])
    ]

    return cot, n


def dang_ky_panel(
    cot,
    cac_panel,
    panel_theo_sha
):

    cot = np.sort(cot).astype(np.int32)

    sha = bam_panel(cot)

    if sha not in panel_theo_sha:

        panel_theo_sha[sha] = len(cac_panel)

        cac_panel.append(cot)

    pid = panel_theo_sha[sha]

    yeu_cau(
        np.array_equal(
            cot,
            cac_panel[pid]
        ),
        "Trung SHA256 nhung khac panel"
    )

    return pid, sha


def tao_ke_hoach(du_lieu_aim, du_lieu_fs):

    metadata = du_lieu_fs["metadata"]

    hang_fs = du_lieu_fs["hang"]

    diem_fs = du_lieu_fs["diem"]

    ix = kiem_tra_anh_xa(
        du_lieu_aim["snp"],
        metadata
    )

    union = np.zeros(
        len(metadata),
        dtype=bool
    )

    cac_dong = []

    cac_panel = []

    panel_theo_sha = {}

    for row in du_lieu_aim[
        "cfg"
    ].itertuples(index=False):

        mask = tao_mask_aim(
            row,
            du_lieu_aim,
            ix
        )

        union |= mask

        thong_tin = {
            cot: getattr(row, cot)
            for cot in KHOA_NHOM
        }

        for i, fs in enumerate(CAC_FS):

            thu_tu, n = xep_hang_trong_tap(
                hang_fs[i],
                mask
            )

            n_duong_hop_le = -1

            if fs in CAC_FS_IMPORTANCE:

                n_duong_hop_le = int(
                    np.count_nonzero(
                        mask
                        & (hang_fs[i] > 0)
                        & (diem_fs[i] > 0)
                    )
                )

            for k in CAC_K:

                dong = dict(
                    thong_tin,
                    AIM=row.Phuong_phap,
                    FS=fs,
                    K=k,
                    So_SNP_giu=int(
                        row.So_SNP_giu
                    ),
                    So_SNP_xep_hang=n,
                    So_SNP_thieu=max(0, k - n),
                    So_SNP_importance_duong_hop_le=(
                        n_duong_hop_le
                    ),
                    Trang_thai="KHONG_DU_SNP",
                    PanelID=-1,
                    SHA256_panel="",
                    So_SNP_importance_duong=-1,
                    So_SNP_importance_0=-1,
                    Ty_le_importance_duong_pct=-1.0
                )

                if n >= k:

                    cot = thu_tu[:k]

                    yeu_cau(
                        len(cot) == k
                        and len(np.unique(cot)) == k
                        and mask[cot].all()
                        and (hang_fs[i, cot] > 0).all(),
                        "Panel chua SNP khong hop le"
                    )

                    pid, sha = dang_ky_panel(
                        cot,
                        cac_panel,
                        panel_theo_sha
                    )

                    dong.update(
                        Trang_thai="KHA_THI",
                        PanelID=pid,
                        SHA256_panel=sha
                    )

                    if fs in CAC_FS_IMPORTANCE:

                        diem = diem_fs[i, cot]

                        n_duong = int(
                            (diem > 0).sum()
                        )

                        n_0 = int(
                            (diem == 0).sum()
                        )

                        yeu_cau(
                            n_duong + n_0 == k
                            and n_duong
                            == min(k, n_duong_hop_le),
                            "Sai importance panel"
                        )

                        dong.update(
                            So_SNP_importance_duong=(
                                n_duong
                            ),
                            So_SNP_importance_0=n_0,
                            Ty_le_importance_duong_pct=(
                                100 * n_duong / k
                            )
                        )

                cac_dong.append(dong)

    ke_hoach = pd.DataFrame(cac_dong)

    yeu_cau(
        union.all()
        and len(ke_hoach) == 3510
        and not ke_hoach.duplicated(
            KHOA_CAU_HINH
        ).any(),
        "Sai union hoac ke hoach panel"
    )

    return ke_hoach, cac_panel


def tong_hop_nhom_aim(ke_hoach):

    khoa = KHOA_NHOM + ["FS", "K"]

    cac_dong = []

    for key, g in ke_hoach.groupby(
        khoa,
        sort=False
    ):

        yeu_cau(
            len(g) == 3
            and set(g["AIM"]) == set(CAC_AIM),
            "Thieu bo ba AIM"
        )

        ok = g.loc[
            g["Trang_thai"] == "KHA_THI"
        ]

        thieu = g.loc[
            g["Trang_thai"] == "KHONG_DU_SNP"
        ]

        dong = dict(zip(khoa, key))

        dong.update(
            So_AIM=3,
            So_AIM_kha_thi=len(ok),
            So_AIM_khong_kha_thi=len(thieu),
            Nhom_day_du=bool(len(ok) == 3),
            AIM_kha_thi="|".join(
                sorted(ok["AIM"])
            ),
            AIM_khong_kha_thi="|".join(
                sorted(thieu["AIM"])
            ),
            So_panel_khac_nhau=int(
                ok["PanelID"].nunique()
            )
        )

        for aim in CAC_AIM:

            r = g.loc[
                g["AIM"] == aim
            ].iloc[0]

            dong[f"PanelID_{aim}"] = int(
                r["PanelID"]
            )

            dong[f"So_SNP_xep_hang_{aim}"] = int(
                r["So_SNP_xep_hang"]
            )

        cac_dong.append(dong)

    df = pd.DataFrame(cac_dong)

    yeu_cau(
        len(df) == 1170,
        "Sai 1170 nhom AIM"
    )

    return df


def kiem_tra_panel_da_luu(
    ke_hoach,
    offsets,
    cols,
    so_cot_fs
):

    yeu_cau(
        len(ke_hoach) == 3510
        and not ke_hoach.duplicated(
            KHOA_CAU_HINH
        ).any(),
        "Sai ke hoach da luu"
    )

    mask = (
        ke_hoach["Trang_thai"] == "KHA_THI"
    )

    yeu_cau(
        set(ke_hoach["Trang_thai"]).issubset({
            "KHA_THI",
            "KHONG_DU_SNP"
        })
        and np.array_equal(
            mask.to_numpy(),
            (
                ke_hoach["So_SNP_xep_hang"]
                >= ke_hoach["K"]
            ).to_numpy()
        ),
        "Sai trang thai kha thi"
    )

    ok = ke_hoach.loc[mask]

    thieu = ke_hoach.loc[~mask]

    yeu_cau(
        (thieu["PanelID"] == -1).all()
        and (thieu["SHA256_panel"] == "").all()
        and (ok["PanelID"] >= 0).all(),
        "Sai PanelID"
    )

    for cot in ["K", "SHA256_panel"]:

        yeu_cau(
            ok.groupby(
                "PanelID"
            )[cot].nunique().eq(1).all(),
            f"PanelID khong dong nhat: {cot}"
        )

    panel = ok.drop_duplicates(
        "PanelID"
    ).sort_values("PanelID")

    n = len(panel)

    yeu_cau(
        offsets.dtype == np.int64
        and cols.dtype == np.int32
        and offsets.ndim == 1
        and cols.ndim == 1
        and len(offsets) == n + 1
        and offsets[0] == 0
        and offsets[-1] == len(cols)
        and (np.diff(offsets) > 0).all(),
        "Sai panels.npz"
    )

    yeu_cau(
        np.array_equal(
            panel["PanelID"].to_numpy(),
            np.arange(n)
        )
        and np.array_equal(
            np.diff(offsets),
            panel["K"].to_numpy()
        )
        and (cols >= 0).all()
        and (cols < so_cot_fs).all()
        and not panel[
            "SHA256_panel"
        ].duplicated().any(),
        "Sai anh xa panel"
    )

    for r in panel.itertuples(index=False):

        pid = int(r.PanelID)

        cot = cols[
            offsets[pid]:offsets[pid + 1]
        ]

        yeu_cau(
            len(cot) == r.K
            and (np.diff(cot) > 0).all()
            and bam_panel(cot)
            == r.SHA256_panel,
            f"Sai SHA256 panel {pid}"
        )


def doi_chieu_panel_nguon(
    ke_hoach,
    offsets,
    cols,
    du_lieu_aim,
    du_lieu_fs
):

    ix = kiem_tra_anh_xa(
        du_lieu_aim["snp"],
        du_lieu_fs["metadata"]
    )

    for row in du_lieu_aim[
        "cfg"
    ].itertuples(index=False):

        mask = tao_mask_aim(
            row,
            du_lieu_aim,
            ix
        )

        loc = (
            ke_hoach["AIM"] == row.Phuong_phap
        )

        for cot in KHOA_NHOM:

            loc &= (
                ke_hoach[cot] == getattr(row, cot)
            )

        df = ke_hoach.loc[loc]

        yeu_cau(
            len(df) == 65,
            "Sai 65 cau hinh FS-K"
        )

        for i, fs in enumerate(CAC_FS):

            hang = du_lieu_fs["hang"][i]

            cot_hop_le = np.flatnonzero(
                mask & (hang > 0)
            )

            # Doi chieu bang sap xep day du,
            # doc lap voi argpartition.

            thu_tu = cot_hop_le[
                np.argsort(hang[cot_hop_le])
            ]

            n = len(thu_tu)

            df_fs = df.loc[df["FS"] == fs]

            yeu_cau(
                sorted(df_fs["K"]) == CAC_K,
                "Thieu K"
            )

            for r in df_fs.itertuples(index=False):

                yeu_cau(
                    r.So_SNP_xep_hang == n
                    and r.So_SNP_thieu
                    == max(0, r.K - n),
                    "Sai so SNP hop le"
                )

                if n < r.K:

                    yeu_cau(
                        r.Trang_thai == "KHONG_DU_SNP",
                        "Sai trang thai khong kha thi"
                    )

                    continue

                pid = int(r.PanelID)

                cot = cols[
                    offsets[pid]:offsets[pid + 1]
                ]

                yeu_cau(
                    r.Trang_thai == "KHA_THI"
                    and np.array_equal(
                        cot,
                        np.sort(thu_tu[:r.K])
                    ),
                    "Panel khong khop Top K"
                )

                if fs in CAC_FS_IMPORTANCE:

                    diem = du_lieu_fs["diem"][i, cot]

                    n_duong = int((diem > 0).sum())

                    n_0 = int((diem == 0).sum())

                    yeu_cau(
                        n_duong
                        == r.So_SNP_importance_duong
                        and n_0
                        == r.So_SNP_importance_0
                        and np.isclose(
                            100 * n_duong / r.K,
                            r.Ty_le_importance_duong_pct,
                            atol=1e-12,
                            rtol=0
                        ),
                        "Sai importance da luu"
                    )


def doc_ke_hoach(fold, cap):

    thu_muc = thu_muc_fold_cap(fold, cap)

    cp = kiem_tra_checkpoint(
        thu_muc / "checkpoint_panel.json",
        buoc="9.3a",
        fold=fold,
        cap=cap
    )

    yeu_cau(
        cp["SHA256_nguon"].get(
            core.ten_file(FILE_CP_TRUOC)
        ) == SHA_TRUOC
        and cp["SHA256_nguon"].get(
            core.ten_file(FILE_CP_FS)
        ) == SHA_FS,
        "Sai checkpoint nguon"
    )

    ke_hoach = doc_csv(
        thu_muc / "ke_hoach.csv"
    )

    with np.load(
        thu_muc / "panels.npz",
        allow_pickle=False
    ) as data:

        offsets = data["offsets"]

        cols = data["cols"]

    kiem_tra_panel_da_luu(
        ke_hoach,
        offsets,
        cols,
        cp["So_cot_FS"]
    )

    n_ok = int(
        (
            ke_hoach["Trang_thai"] == "KHA_THI"
        ).sum()
    )

    yeu_cau(
        n_ok == cp["So_cau_hinh_kha_thi"]
        and len(offsets) - 1
        == cp["So_panel_khac_nhau"],
        "Sai so panel checkpoint"
    )

    return ke_hoach, offsets, cols


def chuan_bi_fold_cap(
    fold,
    cap,
    khoa_aim,
    cp_fs
):

    thu_muc = core.ensure_dir(
        thu_muc_fold_cap(fold, cap)
    )

    file_cp = (
        thu_muc / "checkpoint_panel.json"
    )

    if file_cp.exists():

        cp = kiem_tra_checkpoint(
            file_cp,
            buoc="9.3a",
            fold=fold,
            cap=cap
        )

        doc_ke_hoach(fold, cap)

        return cp

    du_lieu_aim = doc_du_lieu_aim(
        fold,
        cap,
        khoa_aim
    )

    du_lieu_fs = doc_du_lieu_fs(
        fold,
        cap,
        cp_fs
    )

    ke_hoach, cac_panel = tao_ke_hoach(
        du_lieu_aim,
        du_lieu_fs
    )

    nhom = tong_hop_nhom_aim(ke_hoach)

    offsets = np.cumsum(
        [0] + [len(x) for x in cac_panel],
        dtype=np.int64
    )

    cols = (
        np.concatenate(cac_panel).astype(np.int32)
        if cac_panel
        else np.empty(0, dtype=np.int32)
    )

    file_panel = thu_muc / "panels.npz"

    file_ke_hoach = thu_muc / "ke_hoach.csv"

    file_nhom = thu_muc / "nhom_so_sanh_aim.csv"

    file_thieu = (
        thu_muc / "cau_hinh_khong_kha_thi.csv"
    )

    ok = ke_hoach.loc[
        ke_hoach["Trang_thai"] == "KHA_THI"
    ]

    thieu = ke_hoach.loc[
        ke_hoach["Trang_thai"] == "KHONG_DU_SNP"
    ]

    np.savez(
        file_panel,
        offsets=offsets,
        cols=cols
    )

    luu_csv(ke_hoach, file_ke_hoach)

    luu_csv(nhom, file_nhom)

    luu_csv(thieu, file_thieu)

    ke_hoach_luu = doc_csv(file_ke_hoach)

    with np.load(
        file_panel,
        allow_pickle=False
    ) as data:

        offsets_luu = data["offsets"]

        cols_luu = data["cols"]

    kiem_tra_panel_da_luu(
        ke_hoach_luu,
        offsets_luu,
        cols_luu,
        len(du_lieu_fs["metadata"])
    )

    doi_chieu_panel_nguon(
        ke_hoach_luu,
        offsets_luu,
        cols_luu,
        du_lieu_aim,
        du_lieu_fs
    )

    nhom_luu = doc_csv(file_nhom)

    nhom_kiem_tra = tong_hop_nhom_aim(
        ke_hoach_luu
    )

    pd.testing.assert_frame_equal(
        nhom_luu,
        nhom_kiem_tra,
        check_dtype=False
    )

    moc = ok.loc[
        (ok["FS"] == FS_MOC)
        & (ok["K"] == K_MOC)
    ]

    nhom_moc = nhom.loc[
        (nhom["FS"] == FS_MOC)
        & (nhom["K"] == K_MOC)
    ]

    importance = ok.loc[
        ok["FS"].isin(CAC_FS_IMPORTANCE)
    ]

    so_ok = len(ok)

    so_thieu = len(thieu)

    yeu_cau(
        so_ok + so_thieu == 3510,
        "Sai tong cau hinh"
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.3a",
        "Fold": fold,
        "Cap": cap,
        "So_cot_FS": len(
            du_lieu_fs["metadata"]
        ),
        "So_cau_hinh_AIM": 54,
        "So_phuong_phap_FS": 11,
        "So_luot_FS": 13,
        "Khao_sat_K": CAC_K,
        "So_cau_hinh": 3510,
        "So_cau_hinh_kha_thi": so_ok,
        "So_cau_hinh_khong_kha_thi": so_thieu,
        "So_panel_khac_nhau": len(cac_panel),
        "So_panel_tai_su_dung":
            so_ok - len(cac_panel),
        "So_nhom_AIM": 18,
        "So_nhom_so_sanh_AIM": 1170,
        "So_nhom_AIM_day_du": int(
            nhom["Nhom_day_du"].sum()
        ),
        "So_nhom_AIM_khong_day_du": int(
            (~nhom["Nhom_day_du"]).sum()
        ),
        "FS_moc": FS_MOC,
        "K_moc": K_MOC,
        "So_cau_hinh_moc_kha_thi": len(moc),
        "So_cau_hinh_moc_khong_kha_thi":
            54 - len(moc),
        "So_panel_moc": int(
            moc["PanelID"].nunique()
        ),
        "So_nhom_moc_day_du": int(
            nhom_moc["Nhom_day_du"].sum()
        ),
        "So_panel_importance_co_diem_0": int(
            (
                importance["So_SNP_importance_0"] > 0
            ).sum()
        ),
        "So_luot_SNP_importance_0": int(
            importance["So_SNP_importance_0"].sum()
        ),
        "So_cau_hinh_ML_tiem_nang": so_ok * 4,
        "So_luot_fit_ML_tiem_nang":
            len(cac_panel) * 4,
        "So_luot_fit_ML_moi": 0,
        "Thu_hang": (
            "FS 9.2c.2 co dinh, "
            "loc theo tap AIM sau LD"
        ),
        "Importance_khong_ap_dung": -1,
        "PanelID_khong_kha_thi": -1,
        "Tinh_lai_FS": False,
        "Tinh_lai_AIM": False,
        "Tinh_lai_LD": False,
        "Doc_genotype": False,
        "Tu_dong_giam_K": False,
        "Bo_sung_SNP_ngoai_tap": False,
        "Loai_bo_FS": False,
        "Su_dung_test": False,
        "Da_chon_cau_hinh_cuoi_cung": False,
        "SHA256_nguon": bam_file(
            [FILE_CP_TRUOC, FILE_CP_FS]
            + du_lieu_aim["cac_file"]
            + du_lieu_fs["cac_file"]
        ),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file([
            file_panel,
            file_ke_hoach,
            file_nhom,
            file_thieu
        ])
    }

    core.save_json(file_cp, cp)

    return cp


def tong_hop_toan_bo():

    cac_file_cp = [
        thu_muc_fold_cap(fold, cap)
        / "checkpoint_panel.json"
        for fold, cap in product(
            core.FOLDS,
            core.CAPS
        )
    ]

    so_da_co = sum(
        file.exists()
        for file in cac_file_cp
    )

    if so_da_co != 35:

        print(f"Checkpoint Fold-Cap: {so_da_co}/35")

        return

    thu_muc = core.ensure_dir(
        THU_MUC_RA / "tong_hop"
    )

    cac_dong = []

    cac_ke_hoach = []

    cac_nhom = []

    for fold, cap in product(
        core.FOLDS,
        core.CAPS
    ):

        thu_muc_con = thu_muc_fold_cap(
            fold,
            cap
        )

        cp = kiem_tra_checkpoint(
            thu_muc_con / "checkpoint_panel.json",
            buoc="9.3a",
            fold=fold,
            cap=cap
        )

        ke_hoach, _, _ = doc_ke_hoach(
            fold,
            cap
        )

        nhom = doc_csv(
            thu_muc_con / "nhom_so_sanh_aim.csv"
        )

        cac_ke_hoach.append(ke_hoach)

        cac_nhom.append(nhom)

        cac_dong.append({
            ten: gia_tri
            for ten, gia_tri in cp.items()
            if ten in ["Fold", "Cap"]
            or ten.startswith("So_")
        })

    df_fold_cap = pd.DataFrame(cac_dong)

    df_ke_hoach = pd.concat(
        cac_ke_hoach,
        ignore_index=True
    )

    df_nhom = pd.concat(
        cac_nhom,
        ignore_index=True
    )

    yeu_cau(
        len(df_fold_cap) == 35
        and len(df_ke_hoach) == 122850
        and len(df_nhom) == 40950
        and not df_ke_hoach.duplicated(
            KHOA_CAU_HINH
        ).any(),
        "Sai tong hop 35 Fold-Cap"
    )

    df_ke_hoach["Kha_thi"] = (
        df_ke_hoach["Trang_thai"] == "KHA_THI"
    ).astype(int)

    df_fs_k = df_ke_hoach.groupby(
        ["FS", "K"],
        as_index=False
    ).agg(
        So_cau_hinh=("Fold", "size"),
        So_kha_thi=("Kha_thi", "sum")
    )

    df_fs_k["So_khong_kha_thi"] = (
        df_fs_k["So_cau_hinh"]
        - df_fs_k["So_kha_thi"]
    )

    df_fs_k["Ty_le_kha_thi_pct"] = (
        100
        * df_fs_k["So_kha_thi"]
        / df_fs_k["So_cau_hinh"]
    )

    df_aim = df_ke_hoach.groupby(
        ["AIM", "FS", "K"],
        as_index=False
    ).agg(
        So_cau_hinh=("Fold", "size"),
        So_kha_thi=("Kha_thi", "sum")
    )

    df_aim["So_khong_kha_thi"] = (
        df_aim["So_cau_hinh"]
        - df_aim["So_kha_thi"]
    )

    df_nhom["Nhom_day_du"] = (
        df_nhom["Nhom_day_du"].astype(int)
    )

    df_nhom_fs = df_nhom.groupby(
        ["FS", "K"],
        as_index=False
    ).agg(
        So_nhom=("Fold", "size"),
        So_nhom_day_du=("Nhom_day_du", "sum")
    )

    df_nhom_fs["So_nhom_khong_day_du"] = (
        df_nhom_fs["So_nhom"]
        - df_nhom_fs["So_nhom_day_du"]
    )

    yeu_cau(
        len(df_fs_k) == 65
        and len(df_aim) == 195
        and len(df_nhom_fs) == 65
        and (df_fs_k["So_cau_hinh"] == 1890).all()
        and (df_nhom_fs["So_nhom"] == 630).all(),
        "Sai so dong tong hop"
    )

    cac_bang = {
        "tong_hop_fold_cap.csv": df_fold_cap,
        "ke_hoach_122850_cau_hinh.csv": df_ke_hoach,
        "nhom_so_sanh_aim.csv": df_nhom,
        "kha_thi_theo_fs_k.csv": df_fs_k,
        "kha_thi_theo_aim_fs_k.csv": df_aim,
        "nhom_day_du_theo_fs_k.csv": df_nhom_fs
    }

    cac_file = []

    for ten, df in cac_bang.items():

        file = thu_muc / ten

        luu_csv(df, file)

        cac_file.append(file)

    so_ok = int(
        df_fold_cap["So_cau_hinh_kha_thi"].sum()
    )

    so_thieu = int(
        df_fold_cap["So_cau_hinh_khong_kha_thi"].sum()
    )

    so_panel = int(
        df_fold_cap["So_panel_khac_nhau"].sum()
    )

    so_nhom = int(
        df_fold_cap["So_nhom_AIM_day_du"].sum()
    )

    yeu_cau(
        so_ok + so_thieu == 122850
        and so_ok == int(
            df_ke_hoach["Kha_thi"].sum()
        )
        and so_nhom == int(
            df_nhom["Nhom_day_du"].sum()
        ),
        "Sai tong cau hinh"
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.3a",
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_fold_cap": 35,
        "So_AIM": 3,
        "So_phuong_phap_FS": 11,
        "So_luot_FS": 13,
        "Khao_sat_K": CAC_K,
        "So_cau_hinh": 122850,
        "So_cau_hinh_kha_thi": so_ok,
        "So_cau_hinh_khong_kha_thi": so_thieu,
        "So_panel_khac_nhau": so_panel,
        "So_panel_tai_su_dung": so_ok - so_panel,
        "So_nhom_so_sanh_AIM": 40950,
        "So_nhom_AIM_day_du": so_nhom,
        "So_nhom_AIM_khong_day_du": 40950 - so_nhom,
        "So_cau_hinh_ML_ly_thuyet": 491400,
        "So_cau_hinh_ML_tiem_nang": so_ok * 4,
        "So_luot_fit_ML_tiem_nang": so_panel * 4,
        "So_luot_fit_ML_moi": 0,
        "FS_moc": FS_MOC,
        "K_moc": K_MOC,
        "So_file_CSV": len(cac_file),
        "Tinh_lai_FS": False,
        "Doc_genotype": False,
        "Tu_dong_giam_K": False,
        "Bo_sung_SNP_ngoai_tap": False,
        "Loai_bo_FS": False,
        "Su_dung_test": False,
        "Da_chon_cau_hinh_cuoi_cung": False,
        "SHA256_nguon": bam_file([
            FILE_CP_TRUOC,
            FILE_CP_FS
        ]),
        "SHA256_checkpoint": bam_file(cac_file_cp),
        "SHA256_script": bam_file([
            FILE_SCRIPT,
            FILE_CORE
        ]),
        "SHA256_dau_ra": bam_file(cac_file)
    }

    file_cp = thu_muc / "checkpoint.json"

    core.save_json(file_cp, cp)

    print("\nFold-Cap: 35/35")
    print(f"Cau hinh ly thuyet: {122850:,}")
    print(f"Cau hinh kha thi: {so_ok:,}")
    print(f"Cau hinh khong kha thi: {so_thieu:,}")
    print(f"Panel khac nhau: {so_panel:,}")
    print(f"Nhom AIM day du: {so_nhom:,}/40,950")
    print(f"Cau hinh ML tiem nang: {so_ok * 4:,}")
    print(f"Luot fit ML tiem nang: {so_panel * 4:,}")

    print("\nCau hinh khong kha thi theo FS-K:")

    print(
        df_fs_k.loc[
            df_fs_k["So_khong_kha_thi"] > 0
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nNhom AIM theo FS moc:")

    print(
        df_nhom_fs.loc[
            df_nhom_fs["FS"] == FS_MOC
        ].to_string(index=False)
    )

    print("\nLuot fit ML moi: 0")

    print(
        "SHA256 checkpoint:",
        core.sha256_file(file_cp)
    )


def doc_tham_so():

    parser = argparse.ArgumentParser(
        description="9.3a - Chuan bi panel AIM"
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
            args.fold is None
            and args.cap is None,
            "Khong ket hop --all voi --fold/--cap"
        )

    else:

        yeu_cau(
            args.fold is not None
            or args.cap is not None,
            "Chi dinh --fold, --cap hoac --all"
        )

    folds = (
        [args.fold]
        if args.fold is not None
        else core.FOLDS
    )

    caps = (
        [args.cap]
        if args.cap is not None
        else core.CAPS
    )

    return folds, caps


def main():

    folds, caps = doc_tham_so()

    cac_khoa, cp_fs = kiem_tra_dau_vao()

    bat_dau = time.perf_counter()

    for fold, cap in product(folds, caps):

        t0 = time.perf_counter()

        cp = chuan_bi_fold_cap(
            fold,
            cap,
            cac_khoa["aim"],
            cp_fs
        )

        print(
            f"Fold {fold}/{cap}: "
            f"{cp['So_cau_hinh_kha_thi']}/3510 kha thi; "
            f"{cp['So_cau_hinh_khong_kha_thi']} thieu; "
            f"{cp['So_panel_khac_nhau']} panel; "
            f"{cp['So_nhom_AIM_day_du']}/1170 nhom; "
            f"{time.perf_counter() - t0:.2f}s",
            flush=True
        )

        if len(folds) * len(caps) == 1:

            ke_hoach, _, _ = doc_ke_hoach(
                fold,
                cap
            )

            thieu = ke_hoach.loc[
                ke_hoach["Trang_thai"] == "KHONG_DU_SNP"
            ]

            if len(thieu) > 0:

                print("\nCau hinh khong kha thi:")

                print(
                    thieu.groupby(
                        ["AIM", "FS", "K"],
                        as_index=False
                    ).size().to_string(index=False)
                )

            print("\nCau hinh moc:")

            print(
                ke_hoach.loc[
                    (ke_hoach["FS"] == FS_MOC)
                    & (ke_hoach["K"] == K_MOC),
                    [
                        "AIM",
                        "Top_pct",
                        "Cua_so_kb",
                        "Nguong_r2",
                        "Chien_luoc",
                        "So_SNP_xep_hang",
                        "So_SNP_importance_duong",
                        "Trang_thai"
                    ]
                ].to_string(index=False)
            )

            print(
                "\nNhom moc day du:",
                f"{cp['So_nhom_moc_day_du']}/18"
            )

            print(
                "Panel moc khac nhau:",
                cp["So_panel_moc"]
            )

            print(
                "SHA256 checkpoint:",
                core.sha256_file(
                    thu_muc_fold_cap(fold, cap)
                    / "checkpoint_panel.json"
                )
            )

    tong_hop_toan_bo()

    print(
        "Tong thoi gian:",
        f"{time.perf_counter() - bat_dau:.2f}s"
    )


if __name__ == "__main__":
    main()
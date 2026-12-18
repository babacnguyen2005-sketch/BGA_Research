"""
Phase 9 - Core xu ly du lieu toi uu panel AIM-SNP.

1. Khong gian SNP:

    U = B union M

    B intersection M = empty

    |U| = |B| + |M|

Trong do:
- U: hop SNP sau LD cua 54 cau hinh.
- B: SNP co genotype baseline.
- M: SNP co genotype bo sung.

2. Anh xa genotype:

    X[i,j] = X_B[i,b_j] neu b_j >= 0
    X[i,j] = X_M[i,m_j] neu m_j >= 0

Trong do:
- i: chi so ca the.
- j: chi so SNP trong bang anh xa.
- b_j: cot genotype baseline.
- m_j: cot genotype bo sung.
- Gia tri -1 bieu thi SNP khong thuoc nguon.
- X[i,j] thuoc {0,1,2}, ma hoa ALT dosage.

3. Cross-validation:

    Train_f = {i: CV_Fold_i != f}

    Val_f = {i: CV_Fold_i == f}

Voi cap local:

    Train_f,c = Train_f intersection Superpopulation_c
    Val_f,c = Val_f intersection Superpopulation_c

4. Minor Allele Count:

    AC_j = sum(X_ij), i thuoc Train_f,c

    MAC_j = min(AC_j, 2*N - AC_j)

- N: so ca the Training cua Fold-Cap.
- AC_j: tong so ban sao ALT allele.
- MAC_j: tong so ban sao minor allele.

5. Phuong phap:

- Kiem tra SHA256 theo chuoi checkpoint.
- Doc genotype baseline va bo sung bang mmap.
- Kiem tra thu tu SampleID va VariantID.
- Anh xa SNP ve dung cot genotype.
- Chi tao ma tran con khi can su dung.
- Kiem tra MAC tren Training cua tung fold.
- Khong ghi them ma tran genotype toan bo.

6. Gia dinh:

- GenomeBuild GRCh38.
- Genotype uint8, ALT dosage.
- Khong missing, imputation hoac scaling.
- Khong su dung held-out Test.
- Khong loc SNP bang giao cua 5 fold.
- Feature Selection chi fit tren Training.
- Validation chi dung de danh gia.
- CV la danh gia phat trien.
- Held-out Test chi su dung o Phan 12.
"""

from pathlib import Path
from itertools import product
from functools import lru_cache

import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data/processed"

PHASE9 = PROCESSED / "phase9"

REPORTS = ROOT / "reports/phase9"

SPLITS = PROCESSED / "splits"

AIM_ROOT = PROCESSED / "aim_selection"

ML_ROOT = PROCESSED / "ml_benchmark"

GENO_ROOT = (
    PROCESSED / "genotypes/aim_benchmark_full"
)

PANEL_ROOT = AIM_ROOT / "panel_ung_vien"

LD_ROOT = AIM_ROOT / "ld_genome"

FS_ROOT = PHASE9 / "01_feature_selection"

BAO_PHU = FS_ROOT / "bao_phu_genotype"

BO_SUNG = FS_ROOT / "genotype_bo_sung"

FOLDS = list(range(1, 6))

CAPS = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

ALL_METHODS = [
    "AIM_GST",
    "AIM_In",
    "AIM_MI",
    "AIM_RankAvg",
    "AIM_NormMean",
    "ANOVA_F",
    "Chi2",
    "MAC",
    "Random",
    "DT_gini",
    "ANOVA_XGB_gain"
]

RANDOM_SEEDS = [42, 123, 2026]

MODELS = ["KNN", "NB", "DT", "XGB"]

THREADS = 4

BLOCK_SIZE = 1024

SHA_DA_KIEM_TRA = {}


def yeu_cau(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def ensure_dir(thu_muc):

    thu_muc = Path(thu_muc)

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    return thu_muc


def ten_file(file):

    return Path(file).resolve().relative_to(
        ROOT
    ).as_posix()


def sha256_file(file):

    with Path(file).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def doc_json(file):

    with Path(file).open(
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def save_json(file, noi_dung):

    file = Path(file)

    ensure_dir(file.parent)

    file_tam = file.with_suffix(
        ".json.tmp"
    )

    with file_tam.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            noi_dung,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    file_tam.replace(file)


def kiem_tra_sha(file, sha):

    file = Path(file).resolve()

    yeu_cau(
        file.is_file(),
        f"Thieu file: {file}"
    )

    yeu_cau(
        isinstance(sha, str)
        and len(sha) == 64,
        f"SHA256 khong hop le: {file}"
    )

    ten = ten_file(file)

    if ten not in SHA_DA_KIEM_TRA:

        SHA_DA_KIEM_TRA[ten] = (
            sha256_file(file)
        )

    yeu_cau(
        SHA_DA_KIEM_TRA[ten] == sha,
        f"SHA256 khong khop: {file}"
    )


def kiem_tra_file(file, ds_sha):

    ten = ten_file(file)

    yeu_cau(
        ten in ds_sha,
        f"Thieu SHA256: {ten}"
    )

    kiem_tra_sha(
        file,
        ds_sha[ten]
    )


def kiem_tra_danh_sach_sha(ds_sha):

    for ten, sha in ds_sha.items():

        kiem_tra_sha(
            ROOT / ten,
            sha
        )


@lru_cache(maxsize=1)
def doc_khoa():

    file_aim = (
        AIM_ROOT / "khoa_aim_selection.json"
    )

    file_ml = (
        ML_ROOT / "khoa_ml_benchmark.json"
    )

    file_protocol = (
        PHASE9 / "00_thiet_ke/protocol.json"
    )

    file_bao_phu = (
        BAO_PHU / "checkpoint.json"
    )

    file_bo_sung = (
        BO_SUNG / "tong_hop/checkpoint.json"
    )

    cac_file = {
        file_aim:
            "332bc3c67d365be826a621e59897c93267"
            "abdde52eda803f3c803de12ee8471f",

        file_ml:
            "fcb90cc45726aaf4c74df9dd229f7ff9e"
            "5ed68737563c13e4a0f3bbe2ce538a9",

        file_protocol:
            "d25d61b776b1f3c0acd1834162e45052"
            "bb9ed1a245241bcefdec208c5be6a401",

        file_bao_phu:
            "710a1b080316f11fdc39706f83f34115"
            "ec17316620368db5fce504b1009f3ed4",

        file_bo_sung:
            "627c767d87408395264ce6fd8116b398"
            "83c9b0c433a6572a7286d10ba5f22e59"
    }

    for file, sha in cac_file.items():

        kiem_tra_sha(file, sha)

    khoa_aim = doc_json(file_aim)

    khoa_ml = doc_json(file_ml)

    cp_bao_phu = doc_json(file_bao_phu)

    cp_bo_sung = doc_json(file_bo_sung)

    for khoa in [khoa_aim, khoa_ml]:

        yeu_cau(
            khoa["Trang_thai"]
            == "DA_KHOA_KET_QUA",
            "Ket qua Phan 7 hoac 8 chua khoa"
        )

    for cp in [cp_bao_phu, cp_bo_sung]:

        yeu_cau(
            cp["Trang_thai"]
            == "DA_KIEM_CHUNG",
            "Genotype chua kiem chung"
        )

        yeu_cau(
            cp["Su_dung_genotype_test"]
            is False,
            "Phat hien su dung Test"
        )

    yeu_cau(
        cp_bo_sung["Coverage_pct"] == 100.0
        and cp_bo_sung["Tong_missing"] == 0,
        "Genotype bo sung chua day du"
    )

    yeu_cau(
        cp_bo_sung["Tong_luot_SNP_sau_bo_sung"]
        == 4060159,
        "Sai tong SNP union"
    )

    yeu_cau(
        cp_bo_sung["Tong_luot_MAC_khop"]
        == 1439676,
        "Sai tong MAC bo sung"
    )

    yeu_cau(
        len(cp_bo_sung["SHA256_checkpoint"])
        == 35,
        "Sai so checkpoint bo sung"
    )

    kiem_tra_file(
        file_bao_phu,
        cp_bo_sung["SHA256_nguon"]
    )

    file_gt = (
        GENO_ROOT / "tong_hop/checkpoint.json"
    )

    kiem_tra_file(
        file_gt,
        khoa_ml["SHA256_nguon"]
    )

    cp_baseline = doc_json(file_gt)

    return {
        "aim": khoa_aim,
        "ml": khoa_ml,
        "bao_phu": cp_bao_phu,
        "bo_sung": cp_bo_sung,
        "baseline": cp_baseline
    }


def tim_sha(noi_dung, ten):

    ket_qua = set()

    def duyet(obj):

        if isinstance(obj, dict):

            for k, v in obj.items():

                if (
                    k == ten
                    and isinstance(v, str)
                    and len(v) == 64
                ):

                    ket_qua.add(v)

                elif isinstance(v, (dict, list)):

                    duyet(v)

        elif isinstance(obj, list):

            for v in obj:

                duyet(v)

    duyet(noi_dung)

    yeu_cau(
        len(ket_qua) == 1,
        f"Khong xac dinh duoc SHA256: {ten}"
    )

    return next(iter(ket_qua))


@lru_cache(maxsize=1)
def load_cv():

    khoa = doc_khoa()["aim"]

    file_train = SPLITS / "train_samples.txt"

    file_test = SPLITS / "test_samples.txt"

    file_cv = SPLITS / "cv_folds.csv"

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
        encoding="utf-8-sig"
    ).splitlines()

    test = file_test.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    yeu_cau(
        len(train) == len(set(train)) == 2561,
        "Sai danh sach Train"
    )

    yeu_cau(
        len(test) == len(set(test)) == 641,
        "Sai danh sach Test"
    )

    yeu_cau(
        not set(train).intersection(test),
        "Ro ri Train/Test"
    )

    cv = pd.read_csv(
        file_cv,
        dtype={"SampleID": str}
    )

    yeu_cau(
        cv["SampleID"].is_unique
        and set(cv["SampleID"]) == set(train),
        "Sai danh sach CV"
    )

    yeu_cau(
        set(cv["CV_Fold"]) == set(FOLDS),
        "Sai CV_Fold"
    )

    yeu_cau(
        (
            cv.groupby("FamilyGroupFinal")[
                "CV_Fold"
            ].nunique() == 1
        ).all(),
        "Ro ri FamilyGroupFinal"
    )

    return cv.set_index(
        "SampleID"
    ).loc[train]


def cap_label_col(cap):

    yeu_cau(
        cap in CAPS,
        "Cap khong hop le"
    )

    if cap == "5":

        return "Superpopulation"

    return "Population"


def chia_mau(fold, cap):

    yeu_cau(
        fold in FOLDS and cap in CAPS,
        "Fold hoac Cap khong hop le"
    )

    cv = load_cv()

    mask_train = (
        cv["CV_Fold"].to_numpy() != fold
    )

    mask_val = (
        cv["CV_Fold"].to_numpy() == fold
    )

    if cap not in ["5", "26"]:

        mask_cap = (
            cv["Superpopulation"].to_numpy()
            == cap
        )

        mask_train &= mask_cap

        mask_val &= mask_cap

    dong_train = np.flatnonzero(mask_train)

    dong_val = np.flatnonzero(mask_val)

    yeu_cau(
        len(dong_train) > 0
        and len(dong_val) > 0,
        "Tap Training hoac Validation rong"
    )

    nhan = cv[
        cap_label_col(cap)
    ].to_numpy()

    lop = sorted(
        set(nhan[dong_train])
    )

    yeu_cau(
        set(nhan[dong_val]) == set(lop),
        "Danh sach lop Training/Validation khong khop"
    )

    ma_lop = {
        ten: i
        for i, ten in enumerate(lop)
    }

    y_train = np.array([
        ma_lop[x]
        for x in nhan[dong_train]
    ], dtype=np.int64)

    y_val = np.array([
        ma_lop[x]
        for x in nhan[dong_val]
    ], dtype=np.int64)

    return {
        "dong_train": dong_train,
        "dong_val": dong_val,
        "y_train": y_train,
        "y_val": y_val,
        "Danh_sach_lop": lop
    }


def doc_genotype(fold, cap, nguon):

    khoa = doc_khoa()

    if nguon == "baseline":

        thu_muc = (
            GENO_ROOT / f"fold{fold}" / cap
        )

        file_cp = thu_muc / "checkpoint.json"

        sha = tim_sha(
            khoa["baseline"],
            ten_file(file_cp)
        )

        kiem_tra_sha(file_cp, sha)

        file_X = (
            thu_muc / "genotype_aim.npy"
        )

        cot = "Cot_genotype"

    elif nguon == "bo_sung":

        thu_muc = (
            BO_SUNG / f"fold{fold}" / cap
        )

        file_cp = thu_muc / "checkpoint.json"

        kiem_tra_file(
            file_cp,
            khoa["bo_sung"]["SHA256_checkpoint"]
        )

        file_X = (
            thu_muc / "genotype_bo_sung.npy"
        )

        cot = "Cot_genotype_bo_sung"

    else:

        raise ValueError(
            "Nguon genotype khong hop le"
        )

    cp = doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG"
        and cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Sai checkpoint genotype"
    )

    yeu_cau(
        cp["Ma_hoa"] == "ALT dosage"
        and cp["Kieu_du_lieu"] == "uint8"
        and cp["So_missing"] == 0,
        "Sai ma hoa genotype"
    )

    for ten in [
        "Da_impute",
        "Da_scaling",
        "Trich_xuat_test"
    ]:

        yeu_cau(
            cp[ten] is False,
            f"Sai trang thai genotype: {ten}"
        )

    file_snp = (
        thu_muc / "danh_sach_snp.csv"
    )

    file_mau = (
        thu_muc / "danh_sach_mau.csv"
    )

    for file in [
        file_X,
        file_snp,
        file_mau
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    snp = pd.read_csv(file_snp)

    mau = pd.read_csv(
        file_mau,
        dtype={"SampleID": str}
    )

    yeu_cau(
        mau["SampleID"].tolist()
        == load_cv().index.tolist(),
        "Sai thu tu SampleID"
    )

    yeu_cau(
        snp["VariantID"].is_unique,
        "Trung VariantID"
    )

    yeu_cau(
        np.array_equal(
            snp[cot].to_numpy(),
            np.arange(len(snp))
        ),
        "Sai thu tu cot genotype"
    )

    X = np.load(
        file_X,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        X.shape == (2561, len(snp))
        and X.dtype == np.uint8,
        "Sai shape hoac dtype genotype"
    )

    return X, snp


def doc_anh_xa(fold, cap):

    file = (
        BAO_PHU / f"fold{fold}" / cap
        / "anh_xa_genotype.csv"
    )

    kiem_tra_file(
        file,
        doc_khoa()["bao_phu"]["SHA256_dau_ra"]
    )

    df = pd.read_csv(file)

    cot = [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC",
        "Dong_ung_vien",
        "Cot_genotype_baseline",
        "Cot_genotype_bo_sung"
    ]

    yeu_cau(
        df.columns.tolist() == cot,
        "Sai cau truc bang anh xa"
    )

    yeu_cau(
        df["VariantID"].is_unique
        and df["Dong_ung_vien"].is_unique,
        "Trung SNP trong bang anh xa"
    )

    yeu_cau(
        (df["MAC"] >= 5).all(),
        "SNP MAC < 5"
    )

    b = df[
        "Cot_genotype_baseline"
    ].to_numpy(dtype=np.int64)

    m = df[
        "Cot_genotype_bo_sung"
    ].to_numpy(dtype=np.int64)

    yeu_cau(
        (
            ((b >= 0) & (m == -1))
            | ((m >= 0) & (b == -1))
        ).all(),
        "Sai anh xa nguon genotype"
    )

    return df


def kiem_tra_anh_xa(
    anh_xa,
    snp,
    cot
):

    idx = anh_xa[cot].to_numpy(
        dtype=np.int64
    )

    mask = idx >= 0

    idx = idx[mask]

    yeu_cau(
        np.array_equal(
            np.sort(idx),
            np.arange(len(snp))
        ),
        f"Anh xa khong day du: {cot}"
    )

    for ten in [
        "NST",
        "POS",
        "VariantID"
    ]:

        yeu_cau(
            np.array_equal(
                anh_xa.loc[
                    mask, ten
                ].to_numpy(),

                snp.iloc[
                    idx
                ][ten].to_numpy()
            ),
            f"Anh xa khong khop: {cot}, {ten}"
        )


def load_dataset(fold, cap):

    X_b, snp_b = doc_genotype(
        fold, cap, "baseline"
    )

    X_m, snp_m = doc_genotype(
        fold, cap, "bo_sung"
    )

    anh_xa = doc_anh_xa(
        fold, cap
    )

    kiem_tra_anh_xa(
        anh_xa,
        snp_b,
        "Cot_genotype_baseline"
    )

    kiem_tra_anh_xa(
        anh_xa,
        snp_m,
        "Cot_genotype_bo_sung"
    )

    yeu_cau(
        len(anh_xa)
        == X_b.shape[1] + X_m.shape[1],
        "Sai tong SNP genotype"
    )

    du_lieu = {
        "Fold": fold,
        "Cap": cap,
        "X_baseline": X_b,
        "X_bo_sung": X_m,
        "metadata": anh_xa,
        "So_SNP": len(anh_xa),
        "So_SNP_baseline": X_b.shape[1],
        "So_SNP_bo_sung": X_m.shape[1]
    }

    du_lieu.update(
        chia_mau(fold, cap)
    )

    return du_lieu


def load_selected_matrix(
    du_lieu,
    dong,
    cot
):

    dong = np.asarray(
        dong, dtype=np.int64
    )

    cot = np.asarray(
        cot, dtype=np.int64
    )

    yeu_cau(
        dong.ndim == 1 and cot.ndim == 1,
        "Chi so dong/cot phai mot chieu"
    )

    yeu_cau(
        ((dong >= 0) & (dong < 2561)).all(),
        "Chi so mau ngoai pham vi"
    )

    yeu_cau(
        (
            (cot >= 0)
            & (cot < du_lieu["So_SNP"])
        ).all(),
        "Chi so SNP ngoai pham vi"
    )

    yeu_cau(
        len(np.unique(dong)) == len(dong)
        and len(np.unique(cot)) == len(cot),
        "Trung chi so mau hoac SNP"
    )

    meta = du_lieu[
        "metadata"
    ].iloc[cot]

    b = meta[
        "Cot_genotype_baseline"
    ].to_numpy(dtype=np.int64)

    m = meta[
        "Cot_genotype_bo_sung"
    ].to_numpy(dtype=np.int64)

    X = np.full(
        (len(dong), len(cot)),
        255,
        dtype=np.uint8
    )

    mask_b = b >= 0

    mask_m = m >= 0

    if mask_b.any():

        X[:, mask_b] = du_lieu[
            "X_baseline"
        ][np.ix_(
            dong, b[mask_b]
        )]

    if mask_m.any():

        X[:, mask_m] = du_lieu[
            "X_bo_sung"
        ][np.ix_(
            dong, m[mask_m]
        )]

    yeu_cau(
        (X <= 2).all(),
        "Missing hoac dosage khong hop le"
    )

    return X


def load_training_matrix(
    du_lieu,
    cot
):

    return load_selected_matrix(
        du_lieu,
        du_lieu["dong_train"],
        cot
    )


def load_validation_matrix(
    du_lieu,
    cot
):

    return load_selected_matrix(
        du_lieu,
        du_lieu["dong_val"],
        cot
    )


def kiem_tra_mac(du_lieu):

    N = len(
        du_lieu["dong_train"]
    )

    meta = du_lieu["metadata"]

    so_snp = du_lieu["So_SNP"]

    so_khop = 0

    for a in range(
        0, so_snp, BLOCK_SIZE
    ):

        b = min(
            a + BLOCK_SIZE,
            so_snp
        )

        cot = np.arange(a, b)

        X = load_training_matrix(
            du_lieu,
            cot
        )

        ac = X.sum(
            axis=0,
            dtype=np.int64
        )

        mac = np.minimum(
            ac,
            2 * N - ac
        )

        mac_cu = meta.iloc[
            a:b
        ]["MAC"].to_numpy()

        sai = np.flatnonzero(
            mac != mac_cu
        )

        if len(sai) > 0:

            j = int(sai[0])

            vid = meta.iloc[
                a + j
            ]["VariantID"]

            raise ValueError(
                f"MAC khong khop: {vid}, "
                f"cu={mac_cu[j]}, "
                f"moi={mac[j]}"
            )

        so_khop += len(mac)

    return so_khop


def xep_hang(diem, variant_id):

    diem = np.asarray(
        diem, dtype=np.float64
    )

    variant_id = np.asarray(
        variant_id, dtype=str
    )

    yeu_cau(
        diem.ndim == 1
        and variant_id.ndim == 1
        and len(diem) == len(variant_id),
        "Sai kich thuoc diem xep hang"
    )

    yeu_cau(
        not np.isnan(diem).any(),
        "Diem Feature Selection co NaN"
    )

    return np.lexsort(
        (variant_id, -diem)
    )


def chon_top_k(
    thu_tu,
    k,
    mask=None
):

    thu_tu = np.asarray(
        thu_tu, dtype=np.int64
    )

    yeu_cau(
        k > 0,
        "Kich thuoc panel phai duong"
    )

    yeu_cau(
        len(np.unique(thu_tu))
        == len(thu_tu),
        "Trung SNP trong thu hang"
    )

    if mask is not None:

        mask = np.asarray(
            mask, dtype=bool
        )

        yeu_cau(
            (
                (thu_tu >= 0)
                & (thu_tu < len(mask))
            ).all(),
            "Thu hang ngoai pham vi mask"
        )

        thu_tu = thu_tu[
            mask[thu_tu]
        ]

    yeu_cau(
        len(thu_tu) >= k,
        f"Khong du SNP: can {k}, "
        f"co {len(thu_tu)}"
    )

    return thu_tu[:k]


def doc_tham_so():

    if (
        len(sys.argv) == 2
        and sys.argv[1].lower() == "all"
    ):

        return list(product(
            FOLDS, CAPS
        ))

    if len(sys.argv) == 3:

        fold = int(sys.argv[1])

        cap = sys.argv[2]

        yeu_cau(
            fold in FOLDS,
            "Fold khong hop le"
        )

        if cap.lower() == "all":

            return [
                (fold, c)
                for c in CAPS
            ]

        yeu_cau(
            cap in CAPS,
            "Cap khong hop le"
        )

        return [(fold, cap)]

    raise SystemExit(
        "Cach chay: phase9_core.py 1 5 "
        "hoac phase9_core.py all"
    )


def main():

    ke_hoach = doc_tham_so()

    doc_khoa()

    print(
        "SHA256 file khoa va checkpoint: OK"
    )

    tong_snp = 0

    tong_baseline = 0

    tong_bo_sung = 0

    tong_mac = 0

    for fold, cap in ke_hoach:

        du_lieu = load_dataset(
            fold, cap
        )

        so_mac = kiem_tra_mac(
            du_lieu
        )

        so_snp = du_lieu["So_SNP"]

        yeu_cau(
            so_mac == so_snp,
            "Kiem tra MAC chua day du"
        )

        tong_snp += so_snp

        tong_baseline += du_lieu[
            "So_SNP_baseline"
        ]

        tong_bo_sung += du_lieu[
            "So_SNP_bo_sung"
        ]

        tong_mac += so_mac

        print(
            f"Fold {fold} - {cap}: "
            f"Train={len(du_lieu['dong_train'])}, "
            f"Val={len(du_lieu['dong_val'])}, "
            f"Lop={len(du_lieu['Danh_sach_lop'])}, "
            f"SNP={so_snp:,}, "
            f"MAC={so_mac:,}/{so_snp:,}",
            flush=True
        )

        del du_lieu

    if len(ke_hoach) == 35:

        yeu_cau(
            tong_snp == 4060159,
            "Sai tong SNP union"
        )

        yeu_cau(
            tong_baseline == 2620483,
            "Sai tong SNP baseline"
        )

        yeu_cau(
            tong_bo_sung == 1439676,
            "Sai tong SNP bo sung"
        )

    print(
        f"Fold-Cap: {len(ke_hoach)}/35"
    )

    print(
        f"SNP baseline: {tong_baseline:,}"
    )

    print(
        f"SNP bo sung: {tong_bo_sung:,}"
    )

    print(
        f"Tong SNP: {tong_snp:,}"
    )

    print(
        f"MAC khop: {tong_mac:,}"
    )


if __name__ == "__main__":
    main()
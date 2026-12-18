"""
9.2a - Kiem tra do bao phu genotype ung vien.

1. Cong thuc:

    P_j = {SNP_i : 0 < rank_ij <= n_j}

    U = hop(P_1, P_2, ..., P_54)

    R = U giao B

    M = U - B

    Coverage = |R| / |U| * 100

    Missing_pct = |M| / |U| * 100

    D = N * |M| * b

    H_thuc_te = SHA256(file)
    H_thuc_te == H_checkpoint

Trong do:
- P_j: tap SNP cua cau hinh panel j.
- rank_ij: thu hang SNP i trong cau hinh j.
- n_j: so SNP giu lai cua cau hinh j.
- U: hop SNP cua 54 cau hinh.
- B: tap SNP genotype baseline Phan 8.
- R: tap SNP co the tai su dung.
- M: tap SNP can trich xuat bo sung.
- N: so ca the phat trien, N = 2561.
- b: so byte moi genotype, uint8 = 1 byte.
- D: dung luong genotype can bo sung.
- H_thuc_te: SHA256 cua file hien tai.
- H_checkpoint: SHA256 da duoc khoa.

2. Phuong phap:

- Kiem tra protocol 9.1 va cac file khoa.
- Kiem tra checkpoint tong hop genotype tu khoa ML.
- Kiem tra 35 checkpoint genotype tu SHA256_nguon
  cua checkpoint tong hop.
- Kiem tra genotype va metadata tu SHA256_dau_ra.
- Doi chieu ke_hoach_panel voi khoa ML.
- Kiem tra thu tu SampleID, VariantID, Cot_genotype.
- Kiem tra dosage 0/1/2.
- Khoi phuc 54 cau hinh tu 27 mang thu hang.
- Doi chieu SNP giua panel va genotype baseline.
- Xac dinh SNP da co va SNP con thieu.
- Tao bang anh xa genotype.
- Uoc tinh dung luong can bo sung.

3. Gia dinh:

- Genotype duoc ma hoa ALT dosage.
- Rank 0 la SNP khong duoc giu.
- Rank duong bat dau tu 1.
- Top_rieng la tien to cua Union.
- Chi xet hop SNP sau LD cua 1890 cau hinh.
- Moi Fold-Cap duoc xu ly doc lap.
- Khong doc genotype Test.
- Khong tinh lai AIM, LD hoac huan luyen ML.
- Khong sua file da khoa cua Phan 7 va Phan 8.
- Dung luong uoc tinh chua tinh file tam PLINK.
"""

from pathlib import Path
from itertools import product
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

du_lieu = goc / "data/processed"

aim = du_lieu / "aim_selection"
splits = du_lieu / "splits"
ml = du_lieu / "ml_benchmark"

phase9 = du_lieu / "phase9"

genotype = (
    du_lieu / "genotypes"
    / "aim_benchmark_full"
)

thu_muc_ra = (
    phase9 / "01_feature_selection"
    / "bao_phu_genotype"
)

cac_fold = range(1, 6)

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

cac_pp = ["GST", "In", "MI"]

cac_top = [0.1, 0.5, 1.0]

cac_ld = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

cac_chien_luoc = [
    "Union", "Top_rieng"
]

hash_da_kiem_tra = {}


def yeu_cau(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(file):

    file = Path(file)

    with file.open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def kiem_tra_sha(file, sha_mong_doi):

    file = Path(file).resolve()

    yeu_cau(
        file.is_file(),
        f"Thieu file: {file}"
    )

    yeu_cau(
        isinstance(sha_mong_doi, str)
        and len(sha_mong_doi) == 64,
        f"SHA256 khong hop le: {file}"
    )

    if file not in hash_da_kiem_tra:

        hash_da_kiem_tra[file] = (
            tinh_sha256(file)
        )

    yeu_cau(
        hash_da_kiem_tra[file]
        == sha_mong_doi,
        f"SHA256 khong khop: {file}"
    )


def kiem_tra_file(file, danh_sach_sha):

    file = Path(file).resolve()

    ten = file.relative_to(goc).as_posix()

    yeu_cau(
        ten in danh_sach_sha,
        f"Thieu SHA256 trong checkpoint: {ten}"
    )

    kiem_tra_sha(
        file,
        danh_sach_sha[ten]
    )


def doc_json(file):

    with Path(file).open(
        encoding="utf-8-sig"
    ) as f:

        return json.load(f)


def ghi_json(file, noi_dung):

    file = Path(file)

    file_tam = file.with_suffix(
        ".json.tmp"
    )

    with file_tam.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            noi_dung,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    file_tam.replace(file)


def luu_csv(df, file):

    df.to_csv(
        file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.10f"
    )


def kiem_tra_khoa():

    file_protocol = (
        phase9 / "00_thiet_ke"
        / "protocol.json"
    )

    kiem_tra_sha(
        file_protocol,
        "d25d61b776b1f3c0acd1834162e45052"
        "bb9ed1a245241bcefdec208c5be6a401"
    )

    file_qc = (
        splits
        / "khoa_thiet_ke_thuc_nghiem.json"
    )

    kiem_tra_sha(
        file_qc,
        "cd9e90428714d5c5bd05b2d43532e977"
        "b93fb65bc5a0fa727747ccba60858546"
    )

    file_aim = (
        aim / "khoa_aim_selection.json"
    )

    kiem_tra_sha(
        file_aim,
        "332bc3c67d365be826a621e59897c93267"
        "abdde52eda803f3c803de12ee8471f"
    )

    file_ml = (
        ml / "khoa_ml_benchmark.json"
    )

    kiem_tra_sha(
        file_ml,
        "fcb90cc45726aaf4c74df9dd229f7ff9e"
        "5ed68737563c13e4a0f3bbe2ce538a9"
    )

    khoa_qc = doc_json(file_qc)
    khoa_aim = doc_json(file_aim)
    khoa_ml = doc_json(file_ml)

    yeu_cau(
        khoa_qc["QC_genome"]["Trang_thai"]
        == "DA_CO_DINH",
        "QC chua co dinh"
    )

    yeu_cau(
        khoa_qc["QC_genome"]["MAC_toi_thieu"]
        == 5,
        "Sai nguong MAC"
    )

    yeu_cau(
        khoa_aim["Trang_thai"]
        == "DA_KHOA_KET_QUA",
        "AIM chua khoa"
    )

    yeu_cau(
        khoa_aim["So_cau_hinh_panel"] == 1890,
        "Sai so cau hinh AIM"
    )

    yeu_cau(
        khoa_ml["Trang_thai"]
        == "DA_KHOA_KET_QUA",
        "ML chua khoa"
    )

    yeu_cau(
        khoa_ml["Su_dung_test"] is False,
        "ML da su dung Test"
    )

    yeu_cau(
        khoa_ml["So_luot_huan_luyen"] == 840
        and khoa_ml["So_to_hop_tong_hop"] == 168,
        "Sai quy mo ML Benchmark"
    )

    return khoa_aim, khoa_ml


def doc_checkpoint_tong_hop(khoa_ml):

    file_cp = (
        genotype / "tong_hop"
        / "checkpoint.json"
    )

    # Kiem tra checkpoint tong hop tu khoa ML

    kiem_tra_file(
        file_cp,
        khoa_ml["SHA256_nguon"]
    )

    kiem_tra_sha(
        file_cp,
        "f04ba769ada942b352dbd0d8ed9f91d"
        "0a2777718dd58871cbcb3a46e457fbaa0"
    )

    cp = doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        "Genotype tong hop chua kiem chung"
    )

    thong_ke = {
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_AIM": 35,
        "So_panel_AIM": 105,
        "So_bo_du_lieu_ML": 210,
        "So_ca_the_phat_trien": 2561,
        "So_ca_the_test": 641,
        "Tong_missing_AIM": 0
    }

    for ten, gia_tri in thong_ke.items():

        yeu_cau(
            cp[ten] == gia_tri,
            f"Sai checkpoint tong hop: {ten}"
        )

    for ten in [
        "Da_impute",
        "Da_scaling",
        "Da_huan_luyen_ML",
        "Trich_xuat_test",
        "Co_dinh_kich_thuoc_panel"
    ]:

        yeu_cau(
            cp[ten] is False,
            f"Sai trang thai genotype: {ten}"
        )

    yeu_cau(
        cp["Giu_toan_bo_SNP_sau_pruning"]
        is True,
        "Sai cau hinh genotype baseline"
    )

    for ten in [
        "genotype_aim_theo_fold.csv",
        "tong_hop_genotype_aim.csv",
        "ke_hoach_du_lieu_ml.csv"
    ]:

        kiem_tra_file(
            genotype / "tong_hop" / ten,
            cp["SHA256_dau_ra"]
        )

    # Kiem tra du 35 checkpoint trong manifest

    for fold, cap in product(
        cac_fold,
        cac_cap
    ):

        file = (
            genotype / f"fold{fold}"
            / cap / "checkpoint.json"
        )

        kiem_tra_file(
            file,
            cp["SHA256_nguon"]
        )

    return cp


def doc_train(khoa_aim):

    file_train = (
        splits / "train_samples.txt"
    )

    file_test = (
        splits / "test_samples.txt"
    )

    file_cv = splits / "cv_folds.csv"

    for file in [
        file_train,
        file_test,
        file_cv
    ]:

        kiem_tra_file(
            file,
            khoa_aim["SHA256_nguon"]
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
        not (set(train) & set(test)),
        "Ro ri Train/Test"
    )

    cv = pd.read_csv(
        file_cv,
        dtype={"SampleID": str}
    )

    yeu_cau(
        cv["SampleID"].is_unique
        and set(cv["SampleID"]) == set(train),
        "Danh sach CV khong khop Train"
    )

    yeu_cau(
        set(cv["CV_Fold"]) == set(cac_fold),
        "Sai danh sach CV_Fold"
    )

    yeu_cau(
        (
            cv.groupby("FamilyGroupFinal")[
                "CV_Fold"
            ].nunique() == 1
        ).all(),
        "Ro ri nhom gia dinh trong CV"
    )

    cv = cv.set_index(
        "SampleID"
    ).loc[train]

    return train, cv


def doc_panel(fold, cap, khoa_aim):

    thu_muc = (
        aim / "panel_ung_vien"
        / f"fold{fold}" / cap
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    kiem_tra_file(
        file_cp,
        khoa_aim["SHA256_nguon"]
    )

    cp = doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        f"Panel chua kiem chung: {fold}, {cap}"
    )

    yeu_cau(
        cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Sai Fold-Cap panel"
    )

    file_snp = (
        thu_muc / "danh_sach_ung_vien.csv"
    )

    file_hang = (
        thu_muc / "thu_hang_panel.npy"
    )

    file_cau_hinh = (
        thu_muc / "cau_hinh_panel.csv"
    )

    for file in [
        file_snp,
        file_hang,
        file_cau_hinh
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

        kiem_tra_file(
            file,
            khoa_aim["SHA256_nguon"]
        )

    snp = pd.read_csv(
        file_snp,
        float_precision="round_trip"
    )

    cau_hinh = pd.read_csv(
        file_cau_hinh,
        dtype={"Cap": str}
    )

    hang = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        snp["VariantID"].is_unique
        and snp["VariantID"].notna().all(),
        "VariantID ung vien khong hop le"
    )

    yeu_cau(
        (snp["MAC"] >= 5).all(),
        "Phat hien SNP MAC < 5"
    )

    yeu_cau(
        len(snp) == cp["So_SNP_ung_vien"],
        "Sai so SNP ung vien"
    )

    yeu_cau(
        hang.shape == (27, len(snp))
        and hang.dtype == np.uint32,
        "Sai mang thu hang"
    )

    yeu_cau(
        len(cau_hinh) == 54,
        "Khong du 54 cau hinh"
    )

    yeu_cau(
        (cau_hinh["Fold"] == fold).all()
        and (cau_hinh["Cap"] == cap).all(),
        "Sai Fold-Cap trong cau hinh"
    )

    cot_khoa = [
        "Top_pct",
        "Phuong_phap",
        "Cua_so_kb",
        "Nguong_r2",
        "Chien_luoc"
    ]

    mong_doi = {
        (top, pp, cua_so, r2, chien_luoc)
        for top, pp, (cua_so, r2), chien_luoc
        in product(
            cac_top,
            cac_pp,
            cac_ld,
            cac_chien_luoc
        )
    }

    thuc_te = set(
        cau_hinh[cot_khoa].itertuples(
            index=False,
            name=None
        )
    )

    yeu_cau(
        thuc_te == mong_doi,
        "Sai khong gian cau hinh panel"
    )

    yeu_cau(
        set(cau_hinh["Dong_mang"])
        == set(range(27)),
        "Sai chi so mang thu hang"
    )

    return snp, cau_hinh, hang


def doc_genotype(
    fold,
    cap,
    train,
    cv,
    khoa_ml,
    cp_tong_hop
):

    thu_muc = (
        genotype / f"fold{fold}" / cap
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    # Checkpoint tung Fold-Cap nam trong
    # SHA256_nguon cua checkpoint tong hop

    kiem_tra_file(
        file_cp,
        cp_tong_hop["SHA256_nguon"]
    )

    cp = doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        "Genotype chua kiem chung"
    )

    yeu_cau(
        cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Sai Fold-Cap genotype"
    )

    yeu_cau(
        cp["So_ca_the"] == 2561,
        "Sai so ca the genotype"
    )

    yeu_cau(
        cp["Top_pct"] == 1.0
        and cp["Cua_so_kb"] == 500
        and cp["Nguong_r2"] == 0.5
        and cp["Chien_luoc"] == "Union",
        "Sai cau hinh baseline"
    )

    yeu_cau(
        cp["Giu_toan_bo_SNP_sau_pruning"]
        is True,
        "Baseline khong giu toan bo SNP"
    )

    yeu_cau(
        cp["Co_dinh_kich_thuoc_panel"]
        is False,
        "Baseline da co dinh kich thuoc"
    )

    yeu_cau(
        cp["So_missing"] == 0
        and cp["Trich_xuat_test"] is False
        and cp["Da_impute"] is False
        and cp["Da_scaling"] is False,
        "Sai trang thai genotype"
    )

    file_X = (
        thu_muc / "genotype_aim.npy"
    )

    file_snp = (
        thu_muc / "danh_sach_snp.csv"
    )

    file_mau = (
        thu_muc / "danh_sach_mau.csv"
    )

    file_panel = (
        thu_muc / "ke_hoach_panel.csv"
    )

    # Kiem tra file theo hai cap checkpoint

    for file in [
        file_X,
        file_snp,
        file_mau,
        file_panel
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

        kiem_tra_file(
            file,
            cp_tong_hop["SHA256_nguon"]
        )

    # Ke hoach panel con duoc khoa truc tiep
    # trong khoa ML Benchmark

    kiem_tra_file(
        file_panel,
        khoa_ml["SHA256_nguon"]
    )

    snp = pd.read_csv(file_snp)

    mau = pd.read_csv(
        file_mau,
        dtype={"SampleID": str}
    )

    panel = pd.read_csv(
        file_panel,
        dtype={"Cap": str},
        float_precision="round_trip"
    )

    X = np.load(
        file_X,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        mau["SampleID"].tolist() == train,
        "Sai thu tu SampleID genotype"
    )

    yeu_cau(
        snp["VariantID"].is_unique
        and snp["VariantID"].notna().all(),
        "VariantID genotype khong hop le"
    )

    yeu_cau(
        np.array_equal(
            snp["Cot_genotype"].to_numpy(),
            np.arange(len(snp))
        ),
        "Sai thu tu cot genotype"
    )

    yeu_cau(
        X.shape == (2561, len(snp))
        and X.dtype == np.uint8,
        "Sai kich thuoc genotype"
    )

    yeu_cau(
        len(snp) == cp["So_SNP_khong_trung"]
        and len(snp) > 0,
        "Sai so SNP genotype"
    )

    yeu_cau(
        X.max() <= 2,
        "Genotype co gia tri ngoai 0/1/2"
    )

    yeu_cau(
        set(panel["VariantID"])
        == set(snp["VariantID"]),
        "Ke hoach panel khong khop genotype"
    )

    yeu_cau(
        set(panel["Phuong_phap"])
        == set(cac_pp),
        "Sai phuong phap AIM baseline"
    )

    yeu_cau(
        (panel["Fold"] == fold).all()
        and (panel["Cap"] == cap).all(),
        "Sai Fold-Cap ke hoach panel"
    )

    yeu_cau(
        not panel.duplicated([
            "Phuong_phap", "VariantID"
        ]).any(),
        "Trung SNP trong panel baseline"
    )

    yeu_cau(
        (panel["Diem"] > 0).all()
        and (panel["MAC"] >= 5).all(),
        "Sai diem AIM hoac MAC baseline"
    )

    cot = panel["Cot_genotype"].to_numpy(
        dtype=np.int64
    )

    yeu_cau(
        ((cot >= 0) & (cot < len(snp))).all(),
        "Chi so cot genotype ngoai pham vi"
    )

    yeu_cau(
        np.array_equal(
            snp.iloc[cot]["VariantID"].to_numpy(),
            panel["VariantID"].to_numpy()
        ),
        "Sai anh xa VariantID va cot genotype"
    )

    # Xac dinh mau tinh MAC theo fold va cap

    mask_train = (
        cv["CV_Fold"].to_numpy() != fold
    )

    if cap not in ["5", "26"]:

        mask_train &= (
            cv["Superpopulation"].to_numpy()
            == cap
        )

    n_train = int(mask_train.sum())

    yeu_cau(
        n_train == cp["So_ca_the_tinh_MAC"],
        "Sai so mau tinh MAC"
    )

    # Tinh lai MAC theo block de tiet kiem RAM

    chi_so_train = np.flatnonzero(
        mask_train
    )

    mac = np.empty(
        len(snp),
        dtype=np.int64
    )

    kich_thuoc_block = 4096

    for bat_dau in range(
        0,
        len(snp),
        kich_thuoc_block
    ):

        ket_thuc = min(
            bat_dau + kich_thuoc_block,
            len(snp)
        )

        block = X[
            chi_so_train,
            bat_dau:ket_thuc
        ]

        ac = block.sum(
            axis=0,
            dtype=np.int64
        )

        mac[bat_dau:ket_thuc] = np.minimum(
            ac,
            2 * n_train - ac
        )

    yeu_cau(
        (mac >= 5).all(),
        "MAC genotype baseline < 5"
    )

    yeu_cau(
        np.array_equal(
            mac[cot],
            panel["MAC"].to_numpy()
        ),
        "MAC genotype khong khop panel"
    )

    yeu_cau(
        len(panel) == cp["So_kiem_tra_MAC_khop"],
        "Sai tong so kiem tra MAC"
    )

    for pp in cac_pp:

        nhom = panel.loc[
            panel["Phuong_phap"] == pp
        ].sort_values("Hang")

        n = len(nhom)

        yeu_cau(
            n == cp["So_SNP_theo_phuong_phap"][pp],
            f"Sai so SNP baseline: {pp}"
        )

        yeu_cau(
            np.array_equal(
                nhom["Hang"].to_numpy(),
                np.arange(1, n + 1)
            ),
            f"Sai thu hang baseline: {pp}"
        )

    del X

    return snp, panel


def kiem_tra_bao_phu(
    fold,
    cap,
    train,
    cv,
    khoa_aim,
    khoa_ml,
    cp_tong_hop
):

    snp, cau_hinh, hang = doc_panel(
        fold,
        cap,
        khoa_aim
    )

    snp_gt, panel_gt = doc_genotype(
        fold,
        cap,
        train,
        cv,
        khoa_ml,
        cp_tong_hop
    )

    ids = snp["VariantID"].to_numpy()

    tap_gt = set(
        snp_gt["VariantID"]
    )

    mask_da_co = snp["VariantID"].isin(
        tap_gt
    ).to_numpy()

    mask_union = np.zeros(
        len(snp),
        dtype=bool
    )

    ket_qua = []

    for dong in range(27):

        rank = hang[dong]

        rank_duong = rank[rank > 0]

        yeu_cau(
            len(rank_duong) > 0,
            "Mang thu hang rong"
        )

        yeu_cau(
            np.array_equal(
                np.sort(rank_duong),
                np.arange(
                    1,
                    len(rank_duong) + 1
                )
            ),
            f"Thu hang khong lien tuc: "
            f"{fold}, {cap}, {dong}"
        )

        nhom = cau_hinh.loc[
            cau_hinh["Dong_mang"] == dong
        ]

        yeu_cau(
            len(nhom) == 2,
            "Moi dong mang phai co 2 chien luoc"
        )

        yeu_cau(
            set(nhom["Chien_luoc"])
            == {"Union", "Top_rieng"},
            "Sai chien luoc LD"
        )

        for cot in [
            "Top_pct",
            "Phuong_phap",
            "Cua_so_kb",
            "Nguong_r2"
        ]:

            yeu_cau(
                nhom[cot].nunique() == 1,
                f"Sai cau hinh dung chung rank: {cot}"
            )

        n_union = int(
            nhom.loc[
                nhom["Chien_luoc"] == "Union",
                "So_SNP_giu"
            ].iloc[0]
        )

        n_top = int(
            nhom.loc[
                nhom["Chien_luoc"] == "Top_rieng",
                "So_SNP_giu"
            ].iloc[0]
        )

        yeu_cau(
            n_union == len(rank_duong)
            and 0 < n_top <= n_union,
            "Sai kich thuoc Union/Top_rieng"
        )

        for row in nhom.itertuples(
            index=False
        ):

            n = int(row.So_SNP_giu)

            mask = (
                (rank > 0)
                & (rank <= n)
            )

            yeu_cau(
                int(mask.sum()) == n,
                "So SNP khoi phuc khong khop"
            )

            diem = snp[
                f"{row.Phuong_phap}_{cap}"
            ].to_numpy()

            yeu_cau(
                np.isfinite(diem[mask]).all()
                and (diem[mask] > 0).all(),
                "Diem AIM khong hop le"
            )

            # Top_rieng phai dung tien to Union

            if row.Chien_luoc == "Top_rieng":

                muc = snp[
                    f"Muc_top_{row.Phuong_phap}"
                ].to_numpy()

                mask_top = (
                    (rank > 0)
                    & (muc > 0)
                    & (
                        muc <= round(
                            row.Top_pct * 10
                        )
                    )
                )

                yeu_cau(
                    np.array_equal(
                        mask,
                        mask_top
                    ),
                    "Top_rieng khong khop rank"
                )

            mask_union |= mask

            n_co = int(
                (mask & mask_da_co).sum()
            )

            n_thieu = n - n_co

            # Doi chieu 105 panel baseline

            if (
                row.Top_pct == 1.0
                and row.Cua_so_kb == 500
                and row.Nguong_r2 == 0.5
                and row.Chien_luoc == "Union"
            ):

                yeu_cau(
                    n_thieu == 0,
                    "Baseline thieu genotype"
                )

                panel_cu = panel_gt.loc[
                    panel_gt["Phuong_phap"]
                    == row.Phuong_phap
                ].sort_values("Hang")

                chi_so = np.flatnonzero(mask)

                chi_so = chi_so[
                    np.argsort(rank[chi_so])
                ]

                yeu_cau(
                    np.array_equal(
                        ids[chi_so],
                        panel_cu[
                            "VariantID"
                        ].to_numpy()
                    ),
                    "Thu tu panel baseline khong khop"
                )

                yeu_cau(
                    np.array_equal(
                        snp.iloc[chi_so][
                            "MAC"
                        ].to_numpy(),
                        panel_cu[
                            "MAC"
                        ].to_numpy()
                    ),
                    "MAC ung vien khong khop baseline"
                )

            ket_qua.append({
                "Fold": fold,
                "Cap": cap,
                "Dong_mang": dong,
                "Top_pct": row.Top_pct,
                "Phuong_phap": row.Phuong_phap,
                "Cua_so_kb": row.Cua_so_kb,
                "Nguong_r2": row.Nguong_r2,
                "Chien_luoc": row.Chien_luoc,
                "So_SNP_panel": n,
                "So_SNP_da_co": n_co,
                "So_SNP_con_thieu": n_thieu,
                "Coverage_pct": 100 * n_co / n
            })

    mask_tai_su_dung = (
        mask_union & mask_da_co
    )

    mask_thieu = (
        mask_union & ~mask_da_co
    )

    n_union = int(
        mask_union.sum()
    )

    n_co = int(
        mask_tai_su_dung.sum()
    )

    n_thieu = int(
        mask_thieu.sum()
    )

    yeu_cau(
        n_union == n_co + n_thieu
        and n_union > 0,
        "Sai tong SNP"
    )

    yeu_cau(
        n_co == len(snp_gt),
        "Genotype baseline nam ngoai union"
    )

    thu_muc = (
        thu_muc_ra
        / f"fold{fold}" / cap
    )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    cot_snp = [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC"
    ]

    # Danh sach SNP can trich xuat bo sung

    snp_thieu = snp.loc[
        mask_thieu,
        cot_snp
    ].copy()

    snp_thieu = snp_thieu.sort_values([
        "NST",
        "POS",
        "VariantID"
    ]).reset_index(drop=True)

    snp_thieu["Cot_genotype_bo_sung"] = (
        np.arange(
            len(snp_thieu),
            dtype=np.int64
        )
    )

    luu_csv(
        snp_thieu,
        thu_muc / "snp_can_bo_sung.csv"
    )

    # Anh xa SNP sau LD den nguon genotype

    snp_union = snp.loc[
        mask_union,
        cot_snp
    ].copy()

    snp_union["Dong_ung_vien"] = (
        np.flatnonzero(mask_union)
    )

    anh_xa_cu = snp_gt.set_index(
        "VariantID"
    )["Cot_genotype"]

    anh_xa_moi = snp_thieu.set_index(
        "VariantID"
    )["Cot_genotype_bo_sung"]

    snp_union["Cot_genotype_baseline"] = (
        snp_union["VariantID"]
        .map(anh_xa_cu)
        .fillna(-1)
        .astype(np.int64)
    )

    snp_union["Cot_genotype_bo_sung"] = (
        snp_union["VariantID"]
        .map(anh_xa_moi)
        .fillna(-1)
        .astype(np.int64)
    )

    da_co = (
        snp_union["Cot_genotype_baseline"] >= 0
    )

    bo_sung = (
        snp_union["Cot_genotype_bo_sung"] >= 0
    )

    yeu_cau(
        (da_co ^ bo_sung).all(),
        "SNP khong co nguon hoac trung nguon"
    )

    yeu_cau(
        int(da_co.sum()) == n_co
        and int(bo_sung.sum()) == n_thieu,
        "Sai so SNP trong bang anh xa"
    )

    yeu_cau(
        snp_union["VariantID"].is_unique,
        "Trung VariantID trong bang anh xa"
    )

    luu_csv(
        snp_union,
        thu_muc / "anh_xa_genotype.csv"
    )

    tong_hop = {
        "Fold": fold,
        "Cap": cap,
        "So_SNP_ung_vien_truoc_LD": len(snp),
        "So_SNP_union_sau_LD": n_union,
        "So_SNP_khong_duoc_giu": (
            len(snp) - n_union
        ),
        "So_SNP_genotype_baseline": len(snp_gt),
        "So_SNP_tai_su_dung": n_co,
        "So_SNP_can_bo_sung": n_thieu,
        "Coverage_pct": 100 * n_co / n_union,
        "Dung_luong_bo_sung_byte": (
            len(train) * n_thieu
        ),
        "So_MAC_baseline_khop": len(panel_gt)
    }

    del hang

    return ket_qua, tong_hop


def main():

    file_cp = (
        thu_muc_ra / "checkpoint.json"
    )

    yeu_cau(
        not file_cp.exists(),
        "Checkpoint 9.2a da ton tai"
    )

    khoa_aim, khoa_ml = kiem_tra_khoa()

    cp_tong_hop = doc_checkpoint_tong_hop(
        khoa_ml
    )

    train, cv = doc_train(
        khoa_aim
    )

    print("SHA256 file khoa va protocol: OK")
    print("SHA256 checkpoint tong hop genotype: OK")
    print("SHA256 checkpoint Fold-Cap: 35/35 OK")

    thu_muc_ra.mkdir(
        parents=True,
        exist_ok=True
    )

    ket_qua = []
    tong_hop = []

    for fold, cap in product(
        cac_fold,
        cac_cap
    ):

        kq, th = kiem_tra_bao_phu(
            fold,
            cap,
            train,
            cv,
            khoa_aim,
            khoa_ml,
            cp_tong_hop
        )

        ket_qua.extend(kq)
        tong_hop.append(th)

        print(
            f"Fold {fold} - {cap}: "
            f"{th['So_SNP_tai_su_dung']:,}/"
            f"{th['So_SNP_union_sau_LD']:,} "
            f"({th['Coverage_pct']:.2f}%), "
            f"thieu {th['So_SNP_can_bo_sung']:,}",
            flush=True
        )

    df = pd.DataFrame(
        ket_qua
    )

    th = pd.DataFrame(
        tong_hop
    )

    yeu_cau(
        len(df) == 1890,
        "Khong du 1890 cau hinh"
    )

    yeu_cau(
        len(th) == 35,
        "Khong du 35 Fold-Cap"
    )

    yeu_cau(
        not df.duplicated([
            "Fold",
            "Cap",
            "Top_pct",
            "Phuong_phap",
            "Cua_so_kb",
            "Nguong_r2",
            "Chien_luoc"
        ]).any(),
        "Trung cau hinh"
    )

    baseline = df.loc[
        (df["Top_pct"] == 1.0)
        & (df["Cua_so_kb"] == 500)
        & (df["Nguong_r2"] == 0.5)
        & (df["Chien_luoc"] == "Union")
    ]

    yeu_cau(
        len(baseline) == 105
        and (
            baseline["So_SNP_con_thieu"] == 0
        ).all(),
        "Baseline khong du 105 panel"
    )

    tong_union = int(
        th["So_SNP_union_sau_LD"].sum()
    )

    tong_co = int(
        th["So_SNP_tai_su_dung"].sum()
    )

    tong_thieu = int(
        th["So_SNP_can_bo_sung"].sum()
    )

    tong_mac = int(
        th["So_MAC_baseline_khop"].sum()
    )

    yeu_cau(
        tong_union == tong_co + tong_thieu,
        "Sai tong SNP union"
    )

    yeu_cau(
        tong_co == cp_tong_hop[
            "Tong_luot_SNP_AIM_khong_trung"
        ],
        "Tong SNP baseline khong khop Phan 8"
    )

    yeu_cau(
        tong_mac == cp_tong_hop[
            "Tong_luot_MAC_khop"
        ],
        "Tong MAC khong khop Phan 8"
    )

    byte_bo_sung = int(
        th["Dung_luong_bo_sung_byte"].sum()
    )

    dung_luong_trong = shutil.disk_usage(
        goc
    ).free

    tong_hop_cap = th.groupby(
        "Cap",
        as_index=False
    ).agg(
        So_fold=("Fold", "nunique"),
        So_SNP_union=(
            "So_SNP_union_sau_LD",
            "sum"
        ),
        So_SNP_tai_su_dung=(
            "So_SNP_tai_su_dung",
            "sum"
        ),
        So_SNP_can_bo_sung=(
            "So_SNP_can_bo_sung",
            "sum"
        ),
        Dung_luong_bo_sung_byte=(
            "Dung_luong_bo_sung_byte",
            "sum"
        )
    )

    yeu_cau(
        len(tong_hop_cap) == 7
        and (
            tong_hop_cap["So_fold"] == 5
        ).all(),
        "Sai tong hop 7 cap"
    )

    tong_hop_cap["Coverage_pct"] = (
        100
        * tong_hop_cap["So_SNP_tai_su_dung"]
        / tong_hop_cap["So_SNP_union"]
    )

    luu_csv(
        df,
        thu_muc_ra
        / "bao_phu_1890_cau_hinh.csv"
    )

    luu_csv(
        th,
        thu_muc_ra
        / "bao_phu_35_fold_cap.csv"
    )

    luu_csv(
        tong_hop_cap,
        thu_muc_ra
        / "tong_hop_bao_phu_7_cap.csv"
    )

    manifest = pd.DataFrame([
        {
            "Duong_dan": file.relative_to(
                goc
            ).as_posix(),
            "SHA256": sha
        }
        for file, sha in sorted(
            hash_da_kiem_tra.items(),
            key=lambda x: str(x[0])
        )
    ])

    luu_csv(
        manifest,
        thu_muc_ra
        / "manifest_dau_vao.csv"
    )

    cac_file_ra = sorted(
        thu_muc_ra.rglob("*.csv")
    )

    yeu_cau(
        len(cac_file_ra) == 74,
        "Sai so file CSV dau ra"
    )

    sha_dau_ra = {
        file.relative_to(goc).as_posix():
        tinh_sha256(file)
        for file in cac_file_ra
    }

    ghi_json(
        file_cp,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "Buoc": "9.2a",
            "So_fold": 5,
            "So_cap": 7,
            "So_to_hop_fold_cap": len(th),
            "So_cau_hinh_panel": len(df),
            "So_panel_baseline": len(baseline),
            "Tong_luot_MAC_baseline_khop": (
                tong_mac
            ),
            "Tong_luot_SNP_union": tong_union,
            "Tong_luot_SNP_tai_su_dung": tong_co,
            "Tong_luot_SNP_can_bo_sung": tong_thieu,
            "Coverage_pct": (
                100 * tong_co / tong_union
            ),
            "Dung_luong_bo_sung_byte": (
                byte_bo_sung
            ),
            "Dung_luong_trong_byte": (
                dung_luong_trong
            ),
            "So_file_SHA256_dau_vao": len(manifest),
            "So_file_CSV_dau_ra": len(cac_file_ra),
            "Kiem_tra_SHA256_genotype": True,
            "Kiem_tra_thu_tu_SampleID": True,
            "Kiem_tra_thu_tu_cot_genotype": True,
            "Kiem_tra_dosage": True,
            "Kiem_tra_MAC_baseline": True,
            "Su_dung_genotype_test": False,
            "Da_trich_xuat_bo_sung": False,
            "Da_huan_luyen_ML": False,
            "SHA256_script": tinh_sha256(
                Path(__file__)
            ),
            "SHA256_dau_ra": sha_dau_ra
        }
    )

    print("\nTong hop bao phu:")

    print(
        tong_hop_cap[[
            "Cap",
            "So_SNP_union",
            "So_SNP_tai_su_dung",
            "So_SNP_can_bo_sung",
            "Coverage_pct"
        ]].round(4).to_string(index=False)
    )

    print("\nCau hinh panel: 1890/1890 OK")
    print("Panel baseline: 105/105 OK")
    print("Genotype baseline: 35/35 OK")

    print(
        "Tong MAC baseline khop:",
        f"{tong_mac:,}"
    )

    print(
        "SHA256 dau vao:",
        len(manifest)
    )

    print(
        "Tong luot SNP union:",
        f"{tong_union:,}"
    )

    print(
        "Tong luot SNP tai su dung:",
        f"{tong_co:,}"
    )

    print(
        "Tong luot SNP can bo sung:",
        f"{tong_thieu:,}"
    )

    print(
        "Coverage:",
        f"{100 * tong_co / tong_union:.4f}%"
    )

    print(
        "Genotype bo sung uoc tinh:",
        f"{byte_bo_sung / 1024**3:.4f} GiB"
    )

    print(
        "Dung luong trong:",
        f"{dung_luong_trong / 1024**3:.4f} GiB"
    )

    print(
        "SHA256 checkpoint:",
        tinh_sha256(file_cp)
    )


if __name__ == "__main__":
    main()
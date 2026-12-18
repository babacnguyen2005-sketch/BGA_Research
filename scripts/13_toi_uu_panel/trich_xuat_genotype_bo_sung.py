"""
9.2b - Trich xuat genotype bo sung.

1. Tap SNP:

    U = hop(P_1, P_2, ..., P_54)

    M = U - B

Trong do:
- P_j: tap SNP cua cau hinh panel j.
- U: hop SNP sau LD cua 54 cau hinh.
- B: tap SNP genotype baseline.
- M: tap SNP can trich xuat bo sung.

2. Ma hoa genotype:

    X_ALT = 2 - X_REF

- X_REF: so ban sao REF allele do PLINK xuat.
- X_ALT: so ban sao ALT allele.
- X_ALT thuoc {0, 1, 2}.

3. Minor Allele Count:

    AC_j = sum(X_ij)

    MAC_j = min(AC_j, 2*N - AC_j)

Trong do:
- X_ij: ALT dosage cua ca the i tai SNP j.
- N: so ca the Training cua Fold-Cap.
- AC_j: tong so ban sao ALT allele.
- MAC_j: so ban sao minor allele.

4. Kich thuoc ma tran:

    X.shape = (2561, |M|)

    D = 2561 * |M| * 1 byte

5. Phuong phap:

- Kiem tra SHA256 khoa AIM va checkpoint 9.2a.
- Kiem tra manifest SNP can bo sung.
- Kiem tra bang anh xa genotype.
- Kiem tra PGEN, PVAR, PSAM va PLINK.
- Trich xuat genotype theo tung NST.
- Chuyen REF dosage sang ALT dosage.
- Sap xep mau va SNP theo manifest.
- Kiem tra missingness va MAC theo Training.
- Luu genotype uint8 bang memory mapping.
- Tao checkpoint rieng cho tung Fold-Cap.
- Ho tro tiep tuc khi qua trinh bi gian doan.

6. Gia dinh:

- GenomeBuild GRCh38.
- Biallelic SNP ACGT.
- VariantID co dang NST:POS:REF:ALT.
- PLINK export A dem REF allele.
- FID bang IID.
- Khong su dung genotype Test.
- Khong tinh lai AIM hoac LD.
- Khong loc them SNP.
- Khong impute, scaling hoac huan luyen ML.
- Khong ghi de genotype baseline.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product

import hashlib
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[2]

du_lieu = goc / "data/processed"

aim = du_lieu / "aim_selection"

splits = du_lieu / "splits"

genome = du_lieu / "genome_train"

plink = goc / "tools/plink2/plink2.exe"

phase9 = du_lieu / "phase9"

bao_phu = (
    phase9 / "01_feature_selection"
    / "bao_phu_genotype"
)

thu_muc_ra = (
    phase9 / "01_feature_selection"
    / "genotype_bo_sung"
)

cac_fold = list(range(1, 6))

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

hash_da_kiem_tra = {}

file_script = Path(__file__).resolve()


def yeu_cau(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(file):

    with Path(file).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def ten_file(file):

    return Path(file).resolve().relative_to(
        goc
    ).as_posix()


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
        encoding="utf-8-sig"
    )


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

    ten = ten_file(file)

    if ten not in hash_da_kiem_tra:

        hash_da_kiem_tra[ten] = (
            tinh_sha256(file)
        )

    yeu_cau(
        hash_da_kiem_tra[ten]
        == sha_mong_doi,
        f"SHA256 khong khop: {file}"
    )


def kiem_tra_file(file, ds_hash):

    ten = ten_file(file)

    yeu_cau(
        ten in ds_hash,
        f"Thieu SHA256: {ten}"
    )

    kiem_tra_sha(
        file,
        ds_hash[ten]
    )


def bam_cac_file(cac_file):

    return {
        ten_file(file): tinh_sha256(file)
        for file in cac_file
    }


def doc_tham_so():

    if len(sys.argv) == 2:

        yeu_cau(
            sys.argv[1].lower() == "all",
            "Tham so khong hop le"
        )

        return list(product(
            cac_fold,
            cac_cap
        ))

    if len(sys.argv) == 3:

        fold = int(sys.argv[1])
        cap = sys.argv[2]

        yeu_cau(
            fold in cac_fold,
            "Fold phai tu 1 den 5"
        )

        if cap.lower() == "all":

            return [
                (fold, c)
                for c in cac_cap
            ]

        yeu_cau(
            cap in cac_cap,
            "Cap khong hop le"
        )

        return [(fold, cap)]

    raise SystemExit(
        "Cach chay:\n"
        "py -3.12 trich_xuat_genotype_bo_sung.py 1 5\n"
        "py -3.12 trich_xuat_genotype_bo_sung.py 1 all\n"
        "py -3.12 trich_xuat_genotype_bo_sung.py all"
    )


def kiem_tra_khoa():

    file_aim = (
        aim / "khoa_aim_selection.json"
    )

    kiem_tra_sha(
        file_aim,
        "332bc3c67d365be826a621e59897c93267"
        "abdde52eda803f3c803de12ee8471f"
    )

    file_protocol = (
        phase9 / "00_thiet_ke"
        / "protocol.json"
    )

    kiem_tra_sha(
        file_protocol,
        "d25d61b776b1f3c0acd1834162e45052"
        "bb9ed1a245241bcefdec208c5be6a401"
    )

    file_cp = bao_phu / "checkpoint.json"

    kiem_tra_sha(
        file_cp,
        "710a1b080316f11fdc39706f83f34115"
        "ec17316620368db5fce504b1009f3ed4"
    )

    khoa_aim = doc_json(file_aim)

    cp = doc_json(file_cp)

    yeu_cau(
        khoa_aim["Trang_thai"]
        == "DA_KHOA_KET_QUA",
        "AIM chua khoa"
    )

    yeu_cau(
        cp["Trang_thai"]
        == "DA_KIEM_CHUNG",
        "9.2a chua kiem chung"
    )

    thong_ke = {
        "Buoc": "9.2a",
        "So_fold": 5,
        "So_cap": 7,
        "So_to_hop_fold_cap": 35,
        "So_cau_hinh_panel": 1890,
        "So_panel_baseline": 105,
        "Tong_luot_MAC_baseline_khop": 6873603,
        "Tong_luot_SNP_union": 4060159,
        "Tong_luot_SNP_tai_su_dung": 2620483,
        "Tong_luot_SNP_can_bo_sung": 1439676,
        "So_file_SHA256_dau_vao": 326,
        "So_file_CSV_dau_ra": 74
    }

    for ten, gia_tri in thong_ke.items():

        yeu_cau(
            cp[ten] == gia_tri,
            f"Sai checkpoint 9.2a: {ten}"
        )

    for ten in [
        "Kiem_tra_SHA256_genotype",
        "Kiem_tra_thu_tu_SampleID",
        "Kiem_tra_thu_tu_cot_genotype",
        "Kiem_tra_dosage",
        "Kiem_tra_MAC_baseline"
    ]:

        yeu_cau(
            cp[ten] is True,
            f"9.2a chua kiem tra: {ten}"
        )

    for ten in [
        "Su_dung_genotype_test",
        "Da_trich_xuat_bo_sung",
        "Da_huan_luyen_ML"
    ]:

        yeu_cau(
            cp[ten] is False,
            f"Sai trang thai 9.2a: {ten}"
        )

    yeu_cau(
        len(cp["SHA256_dau_ra"]) == 74,
        "Sai so file dau ra 9.2a"
    )

    for ten, sha in cp[
        "SHA256_dau_ra"
    ].items():

        kiem_tra_sha(
            goc / ten,
            sha
        )

    return khoa_aim, cp


def doc_mau(khoa_aim):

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
        file_cv,
        plink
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
        "Sai danh sach CV"
    )

    yeu_cau(
        set(cv["CV_Fold"]) == set(cac_fold),
        "Sai CV_Fold"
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


def doc_tong_hop(cp):

    file = (
        bao_phu
        / "bao_phu_35_fold_cap.csv"
    )

    kiem_tra_file(
        file,
        cp["SHA256_dau_ra"]
    )

    df = pd.read_csv(
        file,
        dtype={"Cap": str}
    )

    yeu_cau(
        len(df) == 35,
        "Sai so Fold-Cap"
    )

    yeu_cau(
        not df.duplicated([
            "Fold", "Cap"
        ]).any(),
        "Trung Fold-Cap"
    )

    yeu_cau(
        set(df[[
            "Fold", "Cap"
        ]].itertuples(
            index=False,
            name=None
        )) == set(product(
            cac_fold,
            cac_cap
        )),
        "Sai danh sach Fold-Cap"
    )

    yeu_cau(
        (
            df["So_SNP_tai_su_dung"]
            + df["So_SNP_can_bo_sung"]
            == df["So_SNP_union_sau_LD"]
        ).all(),
        "Sai so SNP union"
    )

    yeu_cau(
        int(df["So_SNP_can_bo_sung"].sum())
        == 1439676,
        "Sai tong SNP bo sung"
    )

    yeu_cau(
        (
            df["Dung_luong_bo_sung_byte"]
            == 2561 * df["So_SNP_can_bo_sung"]
        ).all(),
        "Sai dung luong genotype"
    )

    return df.set_index([
        "Fold", "Cap"
    ])


def doc_snp(
    fold,
    cap,
    cp,
    tong_hop
):

    thu_muc = (
        bao_phu / f"fold{fold}" / cap
    )

    file_snp = (
        thu_muc / "snp_can_bo_sung.csv"
    )

    file_anh_xa = (
        thu_muc / "anh_xa_genotype.csv"
    )

    for file in [
        file_snp,
        file_anh_xa
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    snp = pd.read_csv(file_snp)

    anh_xa = pd.read_csv(file_anh_xa)

    th = tong_hop.loc[(fold, cap)]

    yeu_cau(
        len(snp)
        == th["So_SNP_can_bo_sung"],
        "Sai so SNP can bo sung"
    )

    yeu_cau(
        len(anh_xa)
        == th["So_SNP_union_sau_LD"],
        "Sai so SNP anh xa"
    )

    yeu_cau(
        snp["VariantID"].is_unique
        and snp["VariantID"].notna().all(),
        "VariantID bo sung khong hop le"
    )

    yeu_cau(
        anh_xa["VariantID"].is_unique,
        "Trung VariantID trong anh xa"
    )

    yeu_cau(
        np.array_equal(
            snp[
                "Cot_genotype_bo_sung"
            ].to_numpy(),
            np.arange(len(snp))
        ),
        "Sai thu tu cot genotype bo sung"
    )

    da_co = (
        anh_xa["Cot_genotype_baseline"] >= 0
    )

    bo_sung = (
        anh_xa["Cot_genotype_bo_sung"] >= 0
    )

    yeu_cau(
        (da_co ^ bo_sung).all(),
        "Sai nguon genotype"
    )

    yeu_cau(
        int(da_co.sum())
        == th["So_SNP_tai_su_dung"],
        "Sai so SNP tai su dung"
    )

    yeu_cau(
        int(bo_sung.sum()) == len(snp),
        "Sai so SNP bo sung trong anh xa"
    )

    anh_xa_moi = anh_xa.loc[
        bo_sung
    ].sort_values(
        "Cot_genotype_bo_sung"
    ).reset_index(drop=True)

    cot_doi_chieu = [
        "NST",
        "POS",
        "Dong_QC",
        "VariantID",
        "MAC",
        "Cot_genotype_bo_sung"
    ]

    for cot in cot_doi_chieu:

        yeu_cau(
            np.array_equal(
                snp[cot].to_numpy(),
                anh_xa_moi[cot].to_numpy()
            ),
            f"Anh xa genotype khong khop: {cot}"
        )

    yeu_cau(
        snp["NST"].isin(
            range(1, 23)
        ).all(),
        "NST khong hop le"
    )

    yeu_cau(
        (snp["MAC"] >= 5).all(),
        "SNP MAC < 5"
    )

    if len(snp) > 0:

        thong_tin = snp[
            "VariantID"
        ].str.split(
            ":", expand=True
        )

        yeu_cau(
            thong_tin.shape[1] == 4,
            "Sai dinh dang VariantID"
        )

        yeu_cau(
            np.array_equal(
                thong_tin[0].astype(int),
                snp["NST"]
            ),
            "VariantID khong khop NST"
        )

        yeu_cau(
            np.array_equal(
                thong_tin[1].astype(int),
                snp["POS"]
            ),
            "VariantID khong khop POS"
        )

        snp["REF"] = thong_tin[2]
        snp["ALT"] = thong_tin[3]

        yeu_cau(
            snp["REF"].isin(list("ACGT")).all()
            and snp["ALT"].isin(list("ACGT")).all(),
            "Allele khong hop le"
        )

        yeu_cau(
            (snp["REF"] != snp["ALT"]).all(),
            "REF trung ALT"
        )

    else:

        snp["REF"] = pd.Series(dtype=str)
        snp["ALT"] = pd.Series(dtype=str)

    return snp, [file_snp, file_anh_xa]


def kiem_tra_checkpoint_cu(
    file_cp,
    fold,
    cap,
    so_snp
):

    cp = doc_json(file_cp)

    yeu_cau(
        cp["Trang_thai"] == "DA_KIEM_CHUNG",
        "Checkpoint chua hoan thanh"
    )

    yeu_cau(
        cp["Fold"] == fold
        and str(cp["Cap"]) == cap,
        "Sai Fold-Cap checkpoint"
    )

    yeu_cau(
        cp["So_SNP_bo_sung"] == so_snp,
        "Sai so SNP checkpoint"
    )

    yeu_cau(
        cp["So_ca_the"] == 2561
        and cp["So_missing"] == 0
        and cp["So_MAC_khop"] == so_snp,
        "Sai ket qua checkpoint"
    )

    yeu_cau(
        cp["Trich_xuat_test"] is False,
        "Checkpoint da su dung Test"
    )

    kiem_tra_file(
        file_script,
        cp["SHA256_script"]
    )

    for ten, sha in cp[
        "SHA256_nguon"
    ].items():

        kiem_tra_sha(
            goc / ten,
            sha
        )

    for ten, sha in cp[
        "SHA256_dau_ra"
    ].items():

        kiem_tra_sha(
            goc / ten,
            sha
        )

    return cp


def trich_xuat_nst(
    nst,
    nhom,
    X,
    train,
    file_keep,
    thu_muc,
    khoa_aim
):

    pfile = (
        genome / f"chr{nst}_train_gon"
    )

    file_nguon = []

    for duoi in [
        ".pgen",
        ".pvar",
        ".psam"
    ]:

        file = pfile.with_suffix(duoi)

        kiem_tra_file(
            file,
            khoa_aim["SHA256_nguon"]
        )

        file_nguon.append(file)

    file_extract = (
        thu_muc / f"chr{nst}_snp.txt"
    )

    file_extract.write_text(
        "\n".join(
            nhom["VariantID"]
        ) + "\n",
        encoding="utf-8"
    )

    cot_genotype = nhom[
        "Cot_genotype_bo_sung"
    ].to_numpy(dtype=np.int64)

    cot_raw = [
        f"{vid}_{ref}"
        for vid, ref in zip(
            nhom["VariantID"],
            nhom["REF"]
        )
    ]

    mau_index = pd.Index(train)

    file_log = (
        thu_muc
        / f"chr{nst}_genotype.log"
    )

    with TemporaryDirectory(
        dir=thu_muc,
        prefix="tam_"
    ) as tam:

        prefix = Path(tam) / "genotype"

        lenh = [
            str(plink),
            "--pfile", str(pfile),
            "--keep", str(file_keep),
            "--extract", str(file_extract),
            "--export", "A",
            "--threads", "4",
            "--memory", "2048",
            "--out", str(prefix)
        ]

        ket_qua = subprocess.run(
            lenh,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace"
        )

        log_tam = prefix.with_suffix(
            ".log"
        )

        if log_tam.exists():

            shutil.copy2(
                log_tam,
                file_log
            )

        yeu_cau(
            ket_qua.returncode == 0,
            f"PLINK loi chr{nst}:\n"
            f"{ket_qua.stderr}\n"
            f"Log: {file_log}"
        )

        file_raw = prefix.with_suffix(
            ".raw"
        )

        yeu_cau(
            file_raw.is_file(),
            f"Thieu file RAW chr{nst}"
        )

        da_doc = np.zeros(
            len(train),
            dtype=bool
        )

        for raw in pd.read_csv(
            file_raw,
            sep=r"\s+",
            chunksize=128,
            dtype={
                "FID": str,
                "#FID": str,
                "IID": str
            }
        ):

            raw = raw.rename(
                columns={"#FID": "FID"}
            )

            yeu_cau(
                raw["IID"].is_unique,
                f"Trung IID chr{nst}"
            )

            yeu_cau(
                (
                    raw["FID"] == raw["IID"]
                ).all(),
                f"FID khac IID chr{nst}"
            )

            yeu_cau(
                len(raw.columns[6:])
                == len(cot_raw),
                f"Sai so cot RAW chr{nst}"
            )

            yeu_cau(
                set(raw.columns[6:])
                == set(cot_raw),
                f"Sai VariantID hoac REF chr{nst}"
            )

            dong = mau_index.get_indexer(
                raw["IID"]
            )

            yeu_cau(
                (dong >= 0).all(),
                f"Mau ngoai Train chr{nst}"
            )

            yeu_cau(
                not da_doc[dong].any(),
                f"Mau bi doc trung chr{nst}"
            )

            dosage_ref = raw[
                cot_raw
            ].to_numpy()

            yeu_cau(
                np.isin(
                    dosage_ref,
                    [0, 1, 2]
                ).all(),
                f"Missing hoac dosage loi chr{nst}"
            )

            dosage_alt = (
                2 - dosage_ref
            ).astype(np.uint8)

            X[np.ix_(
                dong,
                cot_genotype
            )] = dosage_alt

            da_doc[dong] = True

        yeu_cau(
            da_doc.all(),
            f"Thieu mau chr{nst}"
        )

        yeu_cau(
            file_log.is_file(),
            f"Thieu log PLINK chr{nst}"
        )

    X.flush()

    return (
        lenh,
        file_nguon,
        [file_extract, file_log]
    )


def kiem_tra_mac(
    X,
    snp,
    mask_train
):

    dong_train = np.flatnonzero(
        mask_train
    )

    N = len(dong_train)

    yeu_cau(
        N > 0,
        "Khong co mau Training"
    )

    so_mac_khop = 0

    for a in range(
        0, len(snp), 1024
    ):

        b = min(
            a + 1024,
            len(snp)
        )

        block = X[:, a:b]

        yeu_cau(
            np.isin(
                block,
                [0, 1, 2]
            ).all(),
            "Missing hoac dosage khong hop le"
        )

        gt = block[dong_train, :]

        ac = gt.sum(
            axis=0,
            dtype=np.int64
        )

        mac = np.minimum(
            ac,
            2 * N - ac
        )

        mac_cu = snp.iloc[
            a:b
        ]["MAC"].to_numpy()

        sai = np.flatnonzero(
            mac != mac_cu
        )

        if len(sai) > 0:

            j = int(sai[0])

            vid = snp.iloc[
                a + j
            ]["VariantID"]

            raise ValueError(
                f"MAC khong khop: {vid}; "
                f"MAC cu={mac_cu[j]}, "
                f"MAC moi={mac[j]}"
            )

        yeu_cau(
            (mac >= 5).all(),
            "MAC genotype < 5"
        )

        so_mac_khop += len(mac)

    yeu_cau(
        so_mac_khop == len(snp),
        "Kiem tra MAC chua day du"
    )

    return so_mac_khop


def xu_ly_fold_cap(
    fold,
    cap,
    train,
    cv,
    khoa_aim,
    cp_bao_phu,
    tong_hop
):

    bat_dau = time.perf_counter()

    snp, file_manifest = doc_snp(
        fold,
        cap,
        cp_bao_phu,
        tong_hop
    )

    so_snp = len(snp)

    thu_muc = (
        thu_muc_ra / f"fold{fold}" / cap
    )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    if file_cp.exists():

        cp = kiem_tra_checkpoint_cu(
            file_cp,
            fold,
            cap,
            so_snp
        )

        print(
            f"Fold {fold} - {cap}: "
            f"{so_snp:,} SNP, checkpoint OK",
            flush=True
        )

        return cp

    mask_train = (
        cv["CV_Fold"].to_numpy() != fold
    )

    yeu_cau(
        int(mask_train.sum())
        == khoa_aim["Thong_ke_CV"][
            str(fold)
        ]["Training"],
        "Sai so mau Training cua fold"
    )

    if cap not in ["5", "26"]:

        mask_train &= (
            cv["Superpopulation"].to_numpy()
            == cap
        )

    N = int(mask_train.sum())

    yeu_cau(
        N > 0,
        "Khong co Training theo cap"
    )

    # Kiem tra dung luong truoc trich xuat

    dung_luong_can = (
        len(train) * so_snp
    )

    dung_luong_trong = (
        shutil.disk_usage(goc).free
    )

    # Du phong file RAW va metadata

    yeu_cau(
        dung_luong_trong
        > 4 * dung_luong_can + 1024**3,
        "Khong du dung luong trong"
    )

    file_keep = (
        thu_muc / "train.keep"
    )

    file_keep.write_text(
        "#FID\tIID\n"
        + "".join(
            f"{iid}\t{iid}\n"
            for iid in train
        ),
        encoding="utf-8",
        newline="\n"
    )

    file_X = (
        thu_muc / "genotype_bo_sung.npy"
    )

    file_X_tam = (
        thu_muc / "genotype_bo_sung.npy.tmp"
    )

    cac_file_nguon = [
        aim / "khoa_aim_selection.json",
        phase9 / "00_thiet_ke/protocol.json",
        bao_phu / "checkpoint.json",
        bao_phu / "bao_phu_35_fold_cap.csv",
        splits / "train_samples.txt",
        splits / "test_samples.txt",
        splits / "cv_folds.csv",
        plink,
        *file_manifest
    ]

    cac_file_dau_ra = [
        file_keep
    ]

    cac_lenh = {}

    # Khoi tao ma tran tren dia

    if so_snp > 0:

        X = np.lib.format.open_memmap(
            file_X_tam,
            mode="w+",
            dtype=np.uint8,
            shape=(len(train), so_snp)
        )

        # Gia tri 255 de phat hien o chua ghi

        X[:] = 255

        X.flush()

        try:

            for nst, nhom in snp.groupby(
                "NST", sort=True
            ):

                nst = int(nst)

                lenh, nguon, dau_ra = (
                    trich_xuat_nst(
                        nst,
                        nhom,
                        X,
                        train,
                        file_keep,
                        thu_muc,
                        khoa_aim
                    )
                )

                cac_lenh[str(nst)] = lenh

                cac_file_nguon.extend(
                    nguon
                )

                cac_file_dau_ra.extend(
                    dau_ra
                )

            so_mac_khop = kiem_tra_mac(
                X,
                snp,
                mask_train
            )

            X.flush()

        finally:

            del X

    else:

        with file_X_tam.open("wb") as f:

            np.save(
                f,
                np.empty(
                    (len(train), 0),
                    dtype=np.uint8
                ),
                allow_pickle=False
            )

        so_mac_khop = 0

    file_X_tam.replace(file_X)

    # Luu metadata

    file_snp = (
        thu_muc / "danh_sach_snp.csv"
    )

    file_mau = (
        thu_muc / "danh_sach_mau.csv"
    )

    luu_csv(
        snp,
        file_snp
    )

    luu_csv(
        pd.DataFrame({
            "SampleID": train
        }),
        file_mau
    )

    cac_file_dau_ra.extend([
        file_X,
        file_snp,
        file_mau
    ])

    # Kiem tra ma tran sau khi luu

    X = np.load(
        file_X,
        mmap_mode="r",
        allow_pickle=False
    )

    yeu_cau(
        X.shape == (
            len(train), so_snp
        ),
        "Sai shape genotype"
    )

    yeu_cau(
        X.dtype == np.uint8,
        "Sai dtype genotype"
    )

    for a in range(
        0, so_snp, 1024
    ):

        b = min(
            a + 1024,
            so_snp
        )

        yeu_cau(
            X[:, a:b].max() <= 2,
            "Genotype da luu khong hop le"
        )

    del X

    mau_luu = pd.read_csv(
        file_mau,
        dtype={"SampleID": str}
    )

    yeu_cau(
        mau_luu["SampleID"].tolist()
        == train,
        "Sai thu tu mau da luu"
    )

    snp_luu = pd.read_csv(file_snp)

    yeu_cau(
        snp_luu["VariantID"].tolist()
        == snp["VariantID"].tolist(),
        "Sai thu tu SNP da luu"
    )

    yeu_cau(
        np.array_equal(
            snp_luu[
                "Cot_genotype_bo_sung"
            ].to_numpy(),
            np.arange(so_snp)
        ),
        "Sai cot genotype da luu"
    )

    # Luu SHA256 nguon da kiem tra

    sha_nguon = {}

    for file in cac_file_nguon:

        ten = ten_file(file)

        yeu_cau(
            ten in hash_da_kiem_tra,
            f"Nguon chua kiem tra SHA256: {ten}"
        )

        sha_nguon[ten] = (
            hash_da_kiem_tra[ten]
        )

    sha_dau_ra = bam_cac_file(
        cac_file_dau_ra
    )

    thoi_gian = (
        time.perf_counter() - bat_dau
    )

    cp = {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Buoc": "9.2b",
        "Fold": fold,
        "Cap": cap,
        "GenomeBuild": "GRCh38",
        "So_ca_the": len(train),
        "So_ca_the_tinh_MAC": N,
        "So_SNP_bo_sung": so_snp,
        "So_NST": int(
            snp["NST"].nunique()
        ),
        "So_genotype": (
            len(train) * so_snp
        ),
        "So_MAC_khop": so_mac_khop,
        "So_missing": 0,
        "Ma_hoa": "ALT dosage",
        "Kieu_du_lieu": "uint8",
        "Da_impute": False,
        "Da_scaling": False,
        "Da_huan_luyen_ML": False,
        "Trich_xuat_test": False,
        "Tinh_lai_AIM": False,
        "Tinh_lai_LD": False,
        "Loc_them_SNP": False,
        "Dung_luong_byte": (
            file_X.stat().st_size
        ),
        "Thoi_gian_s": thoi_gian,
        "Lenh_PLINK": cac_lenh,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": bam_cac_file([
            file_script
        ]),
        "SHA256_dau_ra": sha_dau_ra
    }

    ghi_json(
        file_cp,
        cp
    )

    print(
        f"Fold {fold} - {cap}: "
        f"{so_snp:,} SNP, "
        f"MAC {so_mac_khop:,}/{so_snp:,}, "
        f"missing 0, "
        f"{thoi_gian / 60:.2f} phut",
        flush=True
    )

    return cp


def tong_hop_ket_qua(
    tong_hop
):

    ket_qua = []

    sha_checkpoint = {}

    for fold, cap in product(
        cac_fold,
        cac_cap
    ):

        file_cp = (
            thu_muc_ra
            / f"fold{fold}" / cap
            / "checkpoint.json"
        )

        if not file_cp.exists():

            continue

        so_snp = int(
            tong_hop.loc[
                (fold, cap),
                "So_SNP_can_bo_sung"
            ]
        )

        cp = kiem_tra_checkpoint_cu(
            file_cp,
            fold,
            cap,
            so_snp
        )

        sha_checkpoint[
            ten_file(file_cp)
        ] = tinh_sha256(file_cp)

        ket_qua.append({
            "Fold": fold,
            "Cap": cap,
            "So_ca_the": cp["So_ca_the"],
            "So_ca_the_tinh_MAC": (
                cp["So_ca_the_tinh_MAC"]
            ),
            "So_SNP_bo_sung": (
                cp["So_SNP_bo_sung"]
            ),
            "So_MAC_khop": (
                cp["So_MAC_khop"]
            ),
            "So_genotype": (
                cp["So_genotype"]
            ),
            "So_missing": cp["So_missing"],
            "Dung_luong_byte": (
                cp["Dung_luong_byte"]
            ),
            "Thoi_gian_s": (
                cp["Thoi_gian_s"]
            )
        })

    df = pd.DataFrame(ket_qua)

    print(
        f"\nGenotype bo sung: "
        f"{len(df)}/35 Fold-Cap"
    )

    if len(df) != 35:

        return

    yeu_cau(
        int(df["So_SNP_bo_sung"].sum())
        == 1439676,
        "Sai tong SNP bo sung"
    )

    yeu_cau(
        int(df["So_MAC_khop"].sum())
        == 1439676,
        "Sai tong MAC khop"
    )

    yeu_cau(
        int(df["So_missing"].sum()) == 0,
        "Phat hien missing"
    )

    yeu_cau(
        (
            df["So_genotype"]
            == 2561 * df["So_SNP_bo_sung"]
        ).all(),
        "Sai tong genotype"
    )

    th = df.groupby(
        "Cap",
        as_index=False
    ).agg(
        So_fold=("Fold", "nunique"),
        So_SNP_bo_sung=(
            "So_SNP_bo_sung", "sum"
        ),
        So_MAC_khop=(
            "So_MAC_khop", "sum"
        ),
        So_genotype=(
            "So_genotype", "sum"
        ),
        So_missing=(
            "So_missing", "sum"
        ),
        Dung_luong_byte=(
            "Dung_luong_byte", "sum"
        ),
        Thoi_gian_s=(
            "Thoi_gian_s", "sum"
        )
    )

    yeu_cau(
        len(th) == 7
        and (th["So_fold"] == 5).all(),
        "Sai tong hop 7 cap"
    )

    thu_muc = (
        thu_muc_ra / "tong_hop"
    )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_fold = (
        thu_muc
        / "genotype_bo_sung_theo_fold.csv"
    )

    file_cap = (
        thu_muc
        / "tong_hop_genotype_bo_sung.csv"
    )

    file_cp = (
        thu_muc / "checkpoint.json"
    )

    if file_cp.exists():

        cp_cu = doc_json(file_cp)

        yeu_cau(
            cp_cu["Trang_thai"]
            == "DA_KIEM_CHUNG",
            "Checkpoint tong hop chua hoan thanh"
        )

        yeu_cau(
            cp_cu["SHA256_checkpoint"]
            == sha_checkpoint,
            "Checkpoint Fold-Cap da thay doi"
        )

        kiem_tra_file(
            file_script,
            cp_cu["SHA256_script"]
        )

        for ten, sha in cp_cu[
            "SHA256_dau_ra"
        ].items():

            kiem_tra_sha(
                goc / ten,
                sha
            )

        print("Checkpoint tong hop: OK")

        return

    luu_csv(
        df,
        file_fold
    )

    luu_csv(
        th,
        file_cap
    )

    tong_snp = int(
        df["So_SNP_bo_sung"].sum()
    )

    tong_mac = int(
        df["So_MAC_khop"].sum()
    )

    tong_genotype = int(
        df["So_genotype"].sum()
    )

    tong_byte = int(
        df["Dung_luong_byte"].sum()
    )

    tong_thoi_gian = float(
        df["Thoi_gian_s"].sum()
    )

    ghi_json(
        file_cp,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "Buoc": "9.2b",
            "So_fold": 5,
            "So_cap": 7,
            "So_to_hop_fold_cap": 35,
            "So_ca_the": 2561,
            "Tong_luot_SNP_bo_sung": (
                tong_snp
            ),
            "Tong_luot_MAC_khop": (
                tong_mac
            ),
            "Tong_genotype_bo_sung": (
                tong_genotype
            ),
            "Tong_missing": 0,
            "Tong_luot_SNP_baseline": 2620483,
            "Tong_luot_SNP_sau_bo_sung": (
                2620483 + tong_snp
            ),
            "Coverage_pct": 100.0,
            "Ma_hoa": "ALT dosage",
            "Kieu_du_lieu": "uint8",
            "Dung_luong_byte": tong_byte,
            "Tong_thoi_gian_s": (
                tong_thoi_gian
            ),
            "Su_dung_genotype_test": False,
            "Da_impute": False,
            "Da_scaling": False,
            "Da_huan_luyen_ML": False,
            "SHA256_checkpoint": (
                sha_checkpoint
            ),
            "SHA256_nguon": bam_cac_file([
                bao_phu / "checkpoint.json"
            ]),
            "SHA256_script": bam_cac_file([
                file_script
            ]),
            "SHA256_dau_ra": bam_cac_file([
                file_fold,
                file_cap
            ])
        }
    )

    print(
        th[[
            "Cap",
            "So_SNP_bo_sung",
            "So_MAC_khop",
            "So_missing"
        ]].to_string(index=False)
    )

    print(
        "\nTong SNP bo sung:",
        f"{tong_snp:,}"
    )

    print(
        "Tong MAC khop:",
        f"{tong_mac:,}"
    )

    print(
        "Tong genotype bo sung:",
        f"{tong_genotype:,}"
    )

    print("Missing: 0")

    print("Coverage: 100%")

    print(
        "Dung luong genotype:",
        f"{tong_byte / 1024**3:.4f} GiB"
    )

    print(
        "Tong thoi gian:",
        f"{tong_thoi_gian / 3600:.4f} gio"
    )

    print(
        "SHA256 checkpoint:",
        tinh_sha256(file_cp)
    )


def main():

    ke_hoach = doc_tham_so()

    khoa_aim, cp_bao_phu = (
        kiem_tra_khoa()
    )

    train, cv = doc_mau(
        khoa_aim
    )

    tong_hop = doc_tong_hop(
        cp_bao_phu
    )

    print("SHA256 khoa AIM va 9.2a: OK")

    for fold, cap in ke_hoach:

        xu_ly_fold_cap(
            fold,
            cap,
            train,
            cv,
            khoa_aim,
            cp_bao_phu,
            tong_hop
        )

    tong_hop_ket_qua(
        tong_hop
    )


if __name__ == "__main__":
    main()
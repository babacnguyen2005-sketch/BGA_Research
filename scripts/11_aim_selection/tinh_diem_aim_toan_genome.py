"""
Tính AIM Scoring toàn genome theo từng CV fold.

Tần suất genotype:

    q_ig = n_ig / N_i

Tần suất ALT allele:

    p_i = (n01_i + 2 * n11_i) / (2 * N_i)

GST:

    p_tb = sum(p_i) / K

    GST = Var(p_i) / (p_tb * (1 - p_tb))

Informativeness:

    H(p) = -p * ln(p) - (1 - p) * ln(1 - p)

    In = H(p_tb) - sum(H(p_i)) / K

Mutual Information:

    q_tb_g = sum(q_ig) / K

    H(q) = -sum(q_g * ln(q_g))

    MI = H(q_tb) - sum(H(q_i)) / K

Trong đó:
    K: Số nhóm.
    N_i: Số cá thể trong nhóm i.
    n_ig: Số genotype g trong nhóm i.
    p_i: Tần suất ALT allele.
    q_ig: Tần suất genotype.

Kiểm tra:

    N = n00 + n01 + n11

    ALT_CT = n01 + 2 * n11

    MAC = min(ALT_CT, 2 * N - ALT_CT)

    MI >= In

Tính 21 điểm cho mỗi SNP:
    Global: GST_5, In_5, MI_5.
    Flat: GST_26, In_26, MI_26.
    Local: GST, In, MI của AFR, AMR, EAS, EUR, SAS.

Sử dụng bộ tính điểm NumPy đã kiểm chứng.
Chỉ sử dụng Training của từng fold.
Không sử dụng Validation và Test để tính điểm.
Không lọc lại MAC trong từng Superpopulation.
Lưu kết quả float64 theo thứ tự SNP sau QC.
"""

from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits, dau_ra, genome, plink,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

from tinh_diem_aim_block import (
    tinh_diem_7_cap,
    kiem_tra_cong_thuc
)

aim = goc / "data/processed/aim_selection"
thu_muc_diem = aim / "diem_aim"
thu_muc_mac5 = dau_ra / "mac5_khao_sat"

thu_muc_diem.mkdir(parents=True, exist_ok=True)

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_cv = splits / "cv_folds.csv"

khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

kich_thuoc = 50000

cac_sieu_pop = ["AFR", "AMR", "EAS", "EUR", "SAS"]

cot_diem = [
    f"{pp}_{cap}"
    for cap in ["5", "26", *cac_sieu_pop]
    for pp in ["GST", "In", "MI"]
]

cot_genotype = [
    "HOM_REF_CT",
    "HET_REF_ALT1_CT",
    "HOM_ALT1_CT"
]

hash_da_kiem_tra = {}


def ten_file(file):
    return file.relative_to(goc).as_posix()


def lay_hash(file):
    ten = ten_file(file)

    if ten not in hash_da_kiem_tra:
        hash_da_kiem_tra[ten] = tinh_sha256(file)

    return hash_da_kiem_tra[ten]


def kiem_tra_hash(ds, nguon):
    for ten, ma_bam in ds.items():
        thuc_te = lay_hash(goc / ten)

        assert thuc_te == ma_bam, ten

        nguon[ten] = thuc_te


def kiem_tra_file(file, ds, nguon):
    ten = ten_file(file)

    assert ten in ds, ten

    kiem_tra_hash(
        {ten: ds[ten]},
        nguon
    )


# Kiểm tra CV và QC đã khóa
nguon_chung = {}

kiem_tra_file(
    file_cv,
    khoa["SHA256_file_dau_vao"],
    nguon_chung
)

nguon_chung[ten_file(file_khoa)] = lay_hash(file_khoa)

file_cp_genome = thu_muc_mac5 / "tong_hop_genome.json"

kiem_tra_file(
    file_cp_genome,
    qc["SHA256_bao_cao"],
    nguon_chung
)

cp_genome = doc_json(file_cp_genome)

assert cp_genome["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp_genome["Nguong_MAC"] == 5
assert cp_genome["So_NST"] == 22

cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique
assert set(cv["CV_Fold"]) == set(range(1, 6))

assert not cv[
    ["SampleID", "Population",
     "Superpopulation", "FamilyGroupFinal"]
].isna().any().any()

assert (
    cv.groupby("FamilyGroupFinal")["CV_Fold"]
    .nunique().max() == 1
)


def chuan_bi_mau(fold):
    mau = cv.loc[cv["CV_Fold"] != fold].copy()

    cac_pop = sorted(mau["Population"].unique())

    assert len(cac_pop) == 26

    assert sorted(
        mau["Superpopulation"].unique()
    ) == cac_sieu_pop

    nhom_sieu_pop = {
        sp: [] for sp in cac_sieu_pop
    }

    so_ca_the = {}
    cac_file_keep = []

    thu_muc_keep = (
        thu_muc_diem / "mau_fold" / f"fold{fold}"
    )

    thu_muc_keep.mkdir(
        parents=True, exist_ok=True
    )

    for i, pop in enumerate(cac_pop):
        mau_pop = mau.loc[
            mau["Population"] == pop
        ]

        ids = sorted(mau_pop["SampleID"])
        sp = mau_pop["Superpopulation"].unique()

        assert len(ids) > 0
        assert len(sp) == 1

        so_ca_the[pop] = len(ids)
        nhom_sieu_pop[sp[0]].append(i)

        file_keep = thu_muc_keep / f"{pop}.keep"

        noi_dung = "#FID\tIID\n" + "".join(
            f"{iid}\t{iid}\n"
            for iid in ids
        )

        if file_keep.exists():
            assert file_keep.read_text(
                encoding="utf-8"
            ) == noi_dung

        else:
            file_keep.write_text(
                noi_dung,
                encoding="utf-8",
                newline="\n"
            )

        cac_file_keep.append(file_keep)

    assert sum(so_ca_the.values()) == len(mau)

    assert [
        len(nhom_sieu_pop[sp])
        for sp in cac_sieu_pop
    ] == [7, 4, 5, 5, 5]

    return (
        len(mau),
        cac_pop,
        so_ca_the,
        nhom_sieu_pop,
        cac_file_keep
    )


def kiem_tra_het_du_lieu(doc):
    try:
        block = doc.get_chunk(1)
    except StopIteration:
        return

    assert len(block) == 0


def kiem_tra_ket_qua_cu(
    file_cp, file_diem, file_snp,
    nst, fold, so_snp, so_mau
):
    cp = doc_json(file_cp)

    assert cp["NST"] == nst
    assert cp["Fold"] == fold
    assert cp["So_SNP"] == so_snp
    assert cp["So_ca_the"] == so_mau
    assert cp["So_cot_diem"] == 21
    assert cp["Cot_diem"] == cot_diem
    assert cp["Kieu_du_lieu"] == "float64"

    assert cp["Thu_tu_SNP"] == ten_file(file_snp)

    assert cp["Loc_lai_MAC_local"] is False

    nguon = {}

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:
        kiem_tra_hash(cp[nhom], nguon)

    assert ten_file(file_snp) in nguon
    assert ten_file(file_cv) in nguon
    assert ten_file(file_khoa) in nguon
    assert ten_file(file_diem) in nguon

    mang = np.load(
        file_diem,
        mmap_mode="r",
        allow_pickle=False
    )

    assert mang.shape == (so_snp, 21)
    assert mang.dtype == np.float64

    del mang


def tao_genotype_count(
    pfile, file_keep, file_snp,
    thu_muc_tam, thu_muc_log, pop
):
    prefix = thu_muc_tam / pop

    lenh = [
        str(plink),
        "--pfile", str(pfile),
        "--keep", str(file_keep),
        "--extract", str(file_snp),
        "--geno-counts",
        "cols=chrom,ref,alt,homref,refalt1,homalt1,missing,nobs",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(prefix)
    ]

    try:
        subprocess.run(
            lenh,
            check=True,
            stdout=subprocess.DEVNULL
        )

    finally:
        file_log = prefix.with_suffix(".log")

        if file_log.exists():
            shutil.copy2(
                file_log,
                thu_muc_log / f"{pop}.log"
            )

    file_count = prefix.with_suffix(".gcount")

    assert file_count.is_file()

    return file_count, lenh


def xu_ly(nst, fold, cau_hinh_mau):
    (
        so_mau,
        cac_pop,
        so_ca_the,
        nhom_sieu_pop,
        cac_file_keep
    ) = cau_hinh_mau

    nguon = dict(nguon_chung)

    # Kiểm tra danh sách SNP sau QC
    file_cp_qc = (
        thu_muc_mac5 / f"chr{nst}_checkpoint.json"
    )

    kiem_tra_file(
        file_cp_qc,
        cp_genome["SHA256_checkpoint"],
        nguon
    )

    cp_qc = doc_json(file_cp_qc)

    assert cp_qc["NST"] == nst
    assert cp_qc["Nguong_MAC"] == 5

    so_snp = cp_qc["So_SNP_giu"][str(fold)]

    file_snp = (
        thu_muc_mac5 / f"chr{nst}_fold{fold}_mac5.txt"
    )

    kiem_tra_file(
        file_snp,
        cp_qc["SHA256_dau_ra"],
        nguon
    )

    # Kiểm tra allele count toàn Training
    file_cp_fold = (
        dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
    )

    kiem_tra_file(
        file_cp_fold,
        qc["SHA256_bao_cao"],
        nguon
    )

    cp_fold = doc_json(file_cp_fold)

    assert cp_fold["Fold"] == fold
    assert cp_fold["So_ca_the"] == so_mau

    file_cp_mac = (
        dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
    )

    kiem_tra_file(
        file_cp_mac,
        cp_fold["SHA256_checkpoint_NST"],
        nguon
    )

    cp_mac = doc_json(file_cp_mac)

    assert cp_mac["NST"] == nst
    assert cp_mac["Fold"] == fold
    assert cp_mac["So_ca_the"] == so_mau
    assert cp_mac["So_SNP"] == cp_qc["So_SNP"]

    file_acount = (
        dau_ra / f"chr{nst}_fold{fold}.acount"
    )

    kiem_tra_file(
        file_acount,
        cp_mac["SHA256_dau_ra"],
        nguon
    )

    kiem_tra_hash(
        cp_mac["SHA256_dau_vao"],
        nguon
    )

    pfile = genome / f"chr{nst}_train_gon"

    for file in [
        plink,
        pfile.with_suffix(".pgen"),
        pfile.with_suffix(".pvar"),
        pfile.with_suffix(".psam")
    ]:
        assert ten_file(file) in nguon

    for file in cac_file_keep:
        nguon[ten_file(file)] = lay_hash(file)

    file_diem = (
        thu_muc_diem
        / f"chr{nst}_fold{fold}_diem_aim.npy"
    )

    file_cp = (
        thu_muc_diem
        / f"chr{nst}_fold{fold}_checkpoint.json"
    )

    # Tái sử dụng checkpoint hợp lệ
    if file_cp.exists():
        kiem_tra_ket_qua_cu(
            file_cp, file_diem, file_snp,
            nst, fold, so_snp, so_mau
        )

        print(
            f"chr{nst} Fold {fold}: "
            f"Đã kiểm chứng {so_snp} SNP"
        )

        return so_snp

    print(
        f"chr{nst} Fold {fold}: "
        f"{so_snp} SNP",
        flush=True
    )

    thu_muc_log = (
        thu_muc_diem / "logs" / f"chr{nst}_fold{fold}"
    )

    thu_muc_log.mkdir(
        parents=True, exist_ok=True
    )

    file_tam = file_diem.with_name(
        file_diem.name + ".tmp"
    )

    tong_diem = np.zeros(21, dtype=np.float64)

    vi_tri = 0
    so_snp_truoc_mac = 0

    cac_lenh = {}
    hash_count_tam = {}

    # Chỉ giữ genotype count trong lúc xử lý
    with TemporaryDirectory(
        prefix=f"tam_chr{nst}_fold{fold}_",
        dir=thu_muc_diem
    ) as tam:

        thu_muc_tam = Path(tam)

        cac_file_count = []

        for pop, file_keep in zip(
            cac_pop, cac_file_keep
        ):
            file_count, lenh = tao_genotype_count(
                pfile,
                file_keep,
                file_snp,
                thu_muc_tam,
                thu_muc_log,
                pop
            )

            cac_file_count.append(file_count)
            cac_lenh[pop] = lenh

            hash_count_tam[pop] = tinh_sha256(
                file_count
            )

        mang_diem = np.lib.format.open_memmap(
            file_tam,
            mode="w+",
            dtype=np.float64,
            shape=(so_snp, 21)
        )

        try:
            with ExitStack() as stack:
                doc_acount = stack.enter_context(
                    pd.read_csv(
                        file_acount,
                        sep=r"\s+",
                        chunksize=kich_thuoc
                    )
                )

                doc_snp = stack.enter_context(
                    pd.read_csv(
                        file_snp,
                        header=None,
                        names=["VariantID"],
                        dtype=str,
                        iterator=True
                    )
                )

                doc_count = [
                    stack.enter_context(
                        pd.read_csv(
                            file,
                            sep=r"\s+",
                            iterator=True
                        )
                    )
                    for file in cac_file_count
                ]

                # Duyệt allele count toàn Training
                for block in doc_acount:
                    so_snp_truoc_mac += len(block)

                    assert (
                        block["#CHROM"] == nst
                    ).all()

                    assert (
                        block["OBS_CT"] == 2 * so_mau
                    ).all()

                    alt_toan_bo = (
                        block["ALT1_CT"].to_numpy()
                    )

                    assert np.isfinite(
                        alt_toan_bo
                    ).all()

                    assert (
                        alt_toan_bo
                        == np.floor(alt_toan_bo)
                    ).all()

                    alt_toan_bo = alt_toan_bo.astype(
                        np.int64
                    )

                    assert (alt_toan_bo >= 0).all()

                    assert (
                        alt_toan_bo <= 2 * so_mau
                    ).all()

                    mac = np.minimum(
                        alt_toan_bo,
                        2 * so_mau - alt_toan_bo
                    )

                    mask = mac >= 5

                    if not mask.any():
                        continue

                    block = block.loc[mask]

                    alt_du_kien = alt_toan_bo[mask]

                    n = len(block)

                    khoa_snp = block[
                        ["ID", "REF", "ALT"]
                    ].to_numpy()

                    ds_snp = doc_snp.get_chunk(n)

                    assert len(ds_snp) == n

                    assert np.array_equal(
                        ds_snp["VariantID"].to_numpy(),
                        block["ID"].to_numpy()
                    )

                    cac_dem = []

                    # Đọc genotype count của 26 Population
                    for pop, doc in zip(
                        cac_pop, doc_count
                    ):
                        df = doc.get_chunk(n)

                        assert len(df) == n

                        assert (
                            df["#CHROM"] == nst
                        ).all()

                        assert np.array_equal(
                            df[["ID", "REF", "ALT"]]
                            .to_numpy(),
                            khoa_snp
                        )

                        assert (
                            df["MISSING_CT"] == 0
                        ).all()

                        assert (
                            df["OBS_CT"]
                            == so_ca_the[pop]
                        ).all()

                        assert all(
                            pd.api.types.is_integer_dtype(
                                df[cot]
                            )
                            for cot in cot_genotype
                        )

                        dem = df[cot_genotype].to_numpy(
                            dtype=np.int32
                        )

                        assert (dem >= 0).all()

                        assert (
                            dem.sum(axis=1)
                            == so_ca_the[pop]
                        ).all()

                        cac_dem.append(dem)

                    genotype_26 = np.stack(cac_dem)

                    dem_tong = genotype_26.sum(axis=0)

                    assert (
                        dem_tong.sum(axis=1)
                        == so_mau
                    ).all()

                    alt = (
                        dem_tong[:, 1]
                        + 2 * dem_tong[:, 2]
                    )

                    # Đối chiếu với allele count đã khóa
                    assert np.array_equal(
                        alt, alt_du_kien
                    )

                    diem = tinh_diem_7_cap(
                        genotype_26,
                        nhom_sieu_pop
                    )

                    assert diem.shape == (n, 21)
                    assert np.isfinite(diem).all()

                    cuoi = vi_tri + n

                    assert cuoi <= so_snp

                    mang_diem[vi_tri:cuoi] = diem

                    tong_diem += diem.sum(axis=0)

                    vi_tri = cuoi

                kiem_tra_het_du_lieu(doc_snp)

                for doc in doc_count:
                    kiem_tra_het_du_lieu(doc)

            assert vi_tri == so_snp

            assert (
                so_snp_truoc_mac == cp_qc["So_SNP"]
            )

            mang_diem.flush()

        finally:
            del mang_diem

        # Kiểm tra mảng đã lưu
        mang = np.load(
            file_tam,
            mmap_mode="r",
            allow_pickle=False
        )

        assert mang.shape == (so_snp, 21)
        assert mang.dtype == np.float64

        del mang

        file_tam.replace(file_diem)

        diem_trung_binh = dict(zip(
            cot_diem,
            (tong_diem / so_snp).tolist()
        ))

        cac_log = [
            thu_muc_log / f"{pop}.log"
            for pop in cac_pop
        ]

        ghi_json(
            file_cp,
            {
                "NST": nst,
                "Fold": fold,
                "So_ca_the": so_mau,
                "So_SNP_truoc_MAC": so_snp_truoc_mac,
                "So_SNP": so_snp,
                "So_cot_diem": 21,
                "Cot_diem": cot_diem,
                "Kieu_du_lieu": "float64",
                "Thu_tu_SNP": ten_file(file_snp),
                "Kich_thuoc_block": kich_thuoc,
                "MAC_toi_thieu": 5,
                "Trong_so_nhom": "Bang nhau",
                "Loc_lai_MAC_local": False,
                "So_ca_the_population": so_ca_the,
                "Diem_trung_binh": diem_trung_binh,
                "Kiem_tra_allele_count": True,
                "Kiem_tra_MI_ge_In": True,
                "Lenh_PLINK": cac_lenh,
                "SHA256_genotype_count_tam": (
                    hash_count_tam
                ),
                "SHA256_nguon": nguon,
                "SHA256_script": bam_cac_file([
                    Path(__file__).resolve(),
                    Path(__file__).resolve().with_name(
                        "tinh_diem_aim_block.py"
                    )
                ]),
                "SHA256_dau_ra": bam_cac_file([
                    file_diem,
                    *cac_log
                ])
            }
        )

    # TemporaryDirectory tự dọn genotype count tạm
    print(
        f"Hoàn thành chr{nst} Fold {fold}: "
        f"{vi_tri} SNP, "
        f"{file_diem.stat().st_size / 1024**2:.2f} MiB"
    )

    return vi_tri


def main():
    kiem_tra_cong_thuc()

    args = sys.argv[1:]

    if args == ["all"]:
        cac_fold = list(range(1, 6))
        cac_nst = list(range(1, 23))

    elif len(args) == 2:
        nst, fold = map(int, args)

        assert 1 <= nst <= 22
        assert 1 <= fold <= 5

        cac_nst = [nst]
        cac_fold = [fold]

    else:
        raise SystemExit(
            "Cách chạy: python tinh_diem_aim_toan_genome.py "
            "<NST> <Fold> hoặc all"
        )

    tong_snp = 0
    so_to_hop = 0

    for fold in cac_fold:
        cau_hinh_mau = chuan_bi_mau(fold)

        tong_fold = 0

        for nst in cac_nst:
            so_snp = xu_ly(
                nst,
                fold,
                cau_hinh_mau
            )

            tong_fold += so_snp
            so_to_hop += 1

        if args == ["all"]:
            assert tong_fold == (
                qc["So_SNP_giu_theo_fold"][str(fold)]
            )

        tong_snp += tong_fold

    if args == ["all"]:
        assert so_to_hop == 110

        assert tong_snp == sum(
            qc["So_SNP_giu_theo_fold"].values()
        )

    print("\nSố tổ hợp NST-Fold:", so_to_hop)
    print("Tổng lượt SNP:", tong_snp)
    print("Tổng số giá trị điểm:", tong_snp * 21)


if __name__ == "__main__":
    main()
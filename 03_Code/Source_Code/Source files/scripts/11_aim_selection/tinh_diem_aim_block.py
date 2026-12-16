"""
Tính đồng thời GST, In và MI bằng NumPy theo block.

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
    K: Số nhóm được so sánh.
    N_i: Số cá thể trong nhóm i.
    n_ig: Số cá thể có genotype g trong nhóm i.
    q_ig: Tần suất genotype g trong nhóm i.
    p_i: Tần suất ALT allele trong nhóm i.

Quy ước:
    0 * ln(0) = 0.
    SNP monomorphic có điểm bằng 0.
    MI >= In với cùng trọng số nhóm.

Tính điểm theo 7 cấp:
    Global: 5 Superpopulation.
    Flat: 26 Population.
    Local: AFR, AMR, EAS, EUR, SAS.

Mỗi SNP có 21 điểm.
Chỉ sử dụng Training của fold tương ứng.
Không lọc lại MAC trong từng Superpopulation.
"""

from pathlib import Path
from contextlib import ExitStack
from itertools import zip_longest
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits, dau_ra,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)


def entropy(p, axis):
    log_p = np.zeros_like(p)

    np.log(
        p,
        out=log_p,
        where=p > 0
    )

    return -(p * log_p).sum(axis=axis)


def tinh_diem(genotype):
    assert genotype.ndim == 3
    assert genotype.shape[0] >= 2
    assert genotype.shape[2] == 3
    assert (genotype >= 0).all()

    tong = genotype.sum(axis=2)

    assert (tong > 0).all()

    # Tần suất genotype và allele
    q = genotype / tong[:, :, None]

    p = (
        genotype[:, :, 1]
        + 2 * genotype[:, :, 2]
    ) / (2 * tong)

    p_tb = p.mean(axis=0)

    # GST
    mau_so = p_tb * (1 - p_tb)

    gst = np.divide(
        p.var(axis=0),
        mau_so,
        out=np.zeros_like(p_tb),
        where=mau_so > 0
    )

    # Informativeness
    af = np.stack([1 - p, p], axis=2)

    in_score = (
        entropy(af.mean(axis=0), axis=1)
        - entropy(af, axis=2).mean(axis=0)
    )

    # Mutual Information
    mi = (
        entropy(q.mean(axis=0), axis=1)
        - entropy(q, axis=2).mean(axis=0)
    )

    assert (gst >= -1e-12).all()
    assert (gst <= 1 + 1e-12).all()

    assert (in_score >= -1e-12).all()
    assert (in_score <= math.log(2) + 1e-12).all()

    assert (mi >= -1e-12).all()
    assert (mi <= math.log(3) + 1e-12).all()

    assert (mi + 1e-12 >= in_score).all()

    diem = np.column_stack([
        np.clip(gst, 0, 1),
        np.clip(in_score, 0, math.log(2)),
        np.clip(mi, 0, math.log(3))
    ])

    # SNP monomorphic trong cấp đang xét
    dem = genotype.sum(axis=0)

    alt = dem[:, 1] + 2 * dem[:, 2]
    obs = 2 * dem.sum(axis=1)

    mono = (alt == 0) | (alt == obs)

    diem[mono] = 0

    return diem


def tinh_diem_7_cap(genotype_26, nhom_sieu_pop):
    cac_sieu_pop = sorted(nhom_sieu_pop)

    genotype_5 = np.stack([
        genotype_26[nhom_sieu_pop[sp]].sum(axis=0)
        for sp in cac_sieu_pop
    ])

    assert np.array_equal(
        genotype_26.sum(axis=0),
        genotype_5.sum(axis=0)
    )

    ket_qua = [
        tinh_diem(genotype_5),
        tinh_diem(genotype_26)
    ]

    for sp in cac_sieu_pop:
        genotype_local = genotype_26[
            nhom_sieu_pop[sp]
        ]

        ket_qua.append(
            tinh_diem(genotype_local)
        )

    return np.column_stack(ket_qua)


def kiem_tra_cong_thuc():
    vi_du = np.array([
        [[25, 50, 25]],
        [[25, 50, 25]]
    ])

    assert np.allclose(
        tinh_diem(vi_du),
        [[0, 0, 0]],
        atol=1e-12
    )

    vi_du = np.array([
        [[100, 0, 0]],
        [[0, 0, 100]]
    ])

    assert np.allclose(
        tinh_diem(vi_du),
        [[1, math.log(2), math.log(2)]],
        atol=1e-12
    )

    vi_du = np.array([
        [[50, 0, 50]],
        [[0, 100, 0]]
    ])

    assert np.allclose(
        tinh_diem(vi_du),
        [[0, 0, math.log(2)]],
        atol=1e-12
    )

    assert np.allclose(
        tinh_diem(vi_du),
        tinh_diem(vi_du[:, :, ::-1]),
        atol=1e-12
    )


def main():
    nst = 22
    fold = 1
    kich_thuoc = 50000

    aim = goc / "data/processed/aim_selection"

    thu_muc_count = (
        aim / f"genotype_counts/chr{nst}_fold{fold}"
    )

    thu_muc_diem = aim / "diem_aim"
    thu_muc_diem.mkdir(
        parents=True, exist_ok=True
    )

    file_cp = (
        aim / "mi"
        / f"chr{nst}_fold{fold}_checkpoint.json"
    )

    cp = doc_json(file_cp)

    assert cp["NST"] == nst
    assert cp["Fold"] == fold
    assert cp["Kiem_tra_MI_ge_In"] is True

    hash_nguon = {}

    for nhom in [
        "SHA256_nguon",
        "SHA256_genotype_count",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:
        for ten, ma_bam in cp[nhom].items():
            if ten not in hash_nguon:
                hash_nguon[ten] = tinh_sha256(
                    goc / ten
                )

            assert hash_nguon[ten] == ma_bam, ten

    file_cv = splits / "cv_folds.csv"

    file_khoa = (
        splits / "khoa_thiet_ke_thuc_nghiem.json"
    )

    file_snp = (
        dau_ra / "mac5_khao_sat"
        / f"chr{nst}_fold{fold}_mac5.txt"
    )

    cac_file_diem = [
        aim / pp / f"chr{nst}_fold{fold}_{pp}.csv"
        for pp in ["gst", "in", "mi"]
    ]

    for file in [
        file_cv, file_khoa, file_snp,
        *cac_file_diem
    ]:
        assert file.relative_to(goc).as_posix() in (
            hash_nguon
        )

    khoa = doc_json(file_khoa)
    qc = khoa["QC_genome"]

    assert qc["Trang_thai"] == "DA_CO_DINH"
    assert qc["MAC_toi_thieu"] == 5

    # Phân nhóm Population
    mau = pd.read_csv(file_cv)

    mau = mau.loc[
        mau["CV_Fold"] != fold
    ].copy()

    assert mau["SampleID"].is_unique
    assert len(mau) == cp["So_ca_the"]

    cac_pop = sorted(mau["Population"].unique())
    cac_sieu_pop = sorted(
        mau["Superpopulation"].unique()
    )

    assert len(cac_pop) == 26
    assert len(cac_sieu_pop) == 5

    nhom_sieu_pop = {
        sp: [] for sp in cac_sieu_pop
    }

    so_ca_the = {}
    cac_file_count = []

    for i, pop in enumerate(cac_pop):
        mau_pop = mau.loc[
            mau["Population"] == pop
        ]

        sp = mau_pop["Superpopulation"].unique()

        assert len(sp) == 1

        nhom_sieu_pop[sp[0]].append(i)

        so_ca_the[pop] = len(mau_pop)

        file = thu_muc_count / f"{pop}.gcount"

        assert file.relative_to(goc).as_posix() in (
            cp["SHA256_genotype_count"]
        )

        cac_file_count.append(file)

    cac_cap = ["5", "26", *cac_sieu_pop]

    cot_diem = [
        f"{pp}_{cap}"
        for cap in cac_cap
        for pp in ["GST", "In", "MI"]
    ]

    assert len(cot_diem) == 21

    so_snp = cp["So_SNP_tinh_diem"]

    file_diem = (
        thu_muc_diem
        / f"chr{nst}_fold{fold}_diem_aim.npy"
    )

    file_tam = file_diem.with_name(
        file_diem.name + ".tmp"
    )

    # Memory mapping
    mang_diem = np.lib.format.open_memmap(
        file_tam,
        mode="w+",
        dtype=np.float64,
        shape=(so_snp, len(cot_diem))
    )

    cot_genotype = [
        "HOM_REF_CT",
        "HET_REF_ALT1_CT",
        "HOM_ALT1_CT"
    ]

    cot_snp = ["VariantID", "REF", "ALT", "MAC"]

    tong_diem = np.zeros(21)

    max_sai_lech = np.zeros(6)

    vi_tri = 0

    kiem_tra_cong_thuc()

    with ExitStack() as stack:
        doc_snp = stack.enter_context(
            pd.read_csv(
                file_snp,
                header=None,
                names=["VariantID"],
                chunksize=kich_thuoc
            )
        )

        doc_diem = [
            stack.enter_context(
                pd.read_csv(
                    file,
                    chunksize=kich_thuoc,
                    float_precision="round_trip"
                )
            )
            for file in cac_file_diem
        ]

        doc_count = [
            stack.enter_context(
                pd.read_csv(
                    file,
                    sep=r"\s+",
                    chunksize=kich_thuoc
                )
            )
            for file in cac_file_count
        ]

        cac_nguon = [
            doc_snp, *doc_diem, *doc_count
        ]

        for block in zip_longest(*cac_nguon):
            assert all(
                b is not None for b in block
            )

            ds_snp, gst, in_score, mi = block[:4]
            cac_pop_count = block[4:]

            assert gst[cot_snp].equals(
                in_score[cot_snp]
            )

            assert gst[cot_snp].equals(
                mi[cot_snp]
            )

            assert np.array_equal(
                ds_snp["VariantID"].to_numpy(),
                gst["VariantID"].to_numpy()
            )

            khoa_snp = gst[
                ["VariantID", "REF", "ALT"]
            ].to_numpy()

            cac_dem = []

            for pop, df in zip(
                cac_pop, cac_pop_count
            ):
                assert (df["#CHROM"] == nst).all()

                assert np.array_equal(
                    df[["ID", "REF", "ALT"]]
                    .to_numpy(),
                    khoa_snp
                )

                assert (
                    df["MISSING_CT"] == 0
                ).all()

                assert (
                    df["OBS_CT"] == so_ca_the[pop]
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
                dem_tong.sum(axis=1) == len(mau)
            ).all()

            alt = (
                dem_tong[:, 1]
                + 2 * dem_tong[:, 2]
            )

            mac = np.minimum(
                alt, 2 * len(mau) - alt
            )

            assert np.array_equal(
                mac, gst["MAC"].to_numpy()
            )

            assert (mac >= 5).all()

            # Tính 21 điểm
            diem = tinh_diem_7_cap(
                genotype_26,
                nhom_sieu_pop
            )

            diem_cu = pd.concat([
                gst[["GST_5", "GST_26"]],
                in_score[["In_5", "In_26"]],
                mi[["MI_5", "MI_26"]]
            ], axis=1)

            diem_cu = diem_cu[
                cot_diem[:6]
            ].to_numpy()

            # Đối chiếu với kết quả cũ
            sai_lech = np.abs(
                diem[:, :6] - diem_cu
            )

            max_sai_lech = np.maximum(
                max_sai_lech,
                sai_lech.max(axis=0)
            )

            assert (sai_lech <= 1e-12).all()
            assert np.isfinite(diem).all()

            cuoi = vi_tri + len(diem)

            assert cuoi <= so_snp

            mang_diem[vi_tri:cuoi] = diem

            tong_diem += diem.sum(axis=0)

            vi_tri = cuoi

    assert vi_tri == so_snp

    mang_diem.flush()
    del mang_diem

    # Kiểm tra file trước khi lưu chính thức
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

    sai_lech_toi_da = dict(zip(
        cot_diem[:6],
        max_sai_lech.tolist()
    ))

    ghi_json(
        thu_muc_diem
        / f"chr{nst}_fold{fold}_checkpoint.json",
        {
            "NST": nst,
            "Fold": fold,
            "So_ca_the": len(mau),
            "So_SNP": so_snp,
            "So_cot_diem": len(cot_diem),
            "Cot_diem": cot_diem,
            "Kieu_du_lieu": "float64",
            "Thu_tu_SNP": (
                file_snp.relative_to(goc).as_posix()
            ),
            "Kich_thuoc_block": kich_thuoc,
            "Trong_so_nhom": "Bang nhau",
            "Loc_lai_MAC_local": False,
            "Diem_trung_binh": diem_trung_binh,
            "Sai_lech_toi_da": sai_lech_toi_da,
            "SHA256_nguon": bam_cac_file([
                file_cp,
                file_cv,
                file_khoa,
                file_snp,
                *cac_file_diem,
                *cac_file_count
            ]),
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve()
            ]),
            "SHA256_dau_ra": bam_cac_file([
                file_diem
            ])
        }
    )

    print("Số cá thể:", len(mau))
    print("Số SNP:", so_snp)
    print("Số điểm mỗi SNP:", len(cot_diem))

    print("\nSai lệch tối đa so với điểm cũ")

    for ten, x in sai_lech_toi_da.items():
        print(ten, f"{x:.3e}")

    print("\nDiem trung binh")

    for ten, x in diem_trung_binh.items():
        print(ten, f"{x:.8f}")

    print(
        "\nDung lượng MiB:",
        round(file_diem.stat().st_size / 1024**2, 2)
    )


if __name__ == "__main__":
    main()
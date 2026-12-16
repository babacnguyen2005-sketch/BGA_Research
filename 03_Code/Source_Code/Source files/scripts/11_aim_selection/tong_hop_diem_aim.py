"""
Tổng hợp và kiểm chứng AIM Scoring toàn genome.

Số tổ hợp:

    N_to_hop = 22 * 5 = 110

Tổng lượt SNP:

    N_SNP = sum(N_nst_fold)

Tổng số giá trị điểm:

    N_diem = N_SNP * 21

Điểm trung bình theo fold:

    Mean_fold = sum(N_chr * Mean_chr) / sum(N_chr)

Trong đó:
    N_chr: Số SNP của NST trong fold.
    Mean_chr: Điểm trung bình của NST.

Miền giá trị:

    0 <= GST <= 1
    0 <= In <= ln(2)
    0 <= MI <= ln(3)

Điều kiện:

    MI >= In

Kiểm tra SHA256, thứ tự SNP theo checkpoint,
kích thước mảng và số lượng SNP theo QC.

Không tính lại điểm.
Không lọc thêm SNP.
Không thay đổi file khóa QC.
"""

from pathlib import Path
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

aim = goc / "data/processed/aim_selection"

thu_muc = aim / "diem_aim"
thu_muc_qc = dau_ra / "mac5_khao_sat"

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_cv = splits / "cv_folds.csv"

khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

cot_diem = [
    f"{pp}_{cap}"
    for cap in cac_cap
    for pp in ["GST", "In", "MI"]
]

gioi_han = np.tile(
    [1.0, math.log(2), math.log(3)],
    7
)

kich_thuoc = 100000

hash_da_kiem_tra = {}


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        if ten not in hash_da_kiem_tra:
            hash_da_kiem_tra[ten] = tinh_sha256(
                goc / ten
            )

        assert hash_da_kiem_tra[ten] == ma_bam, ten


def kiem_tra_file(file, ds):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    kiem_tra_hash({ten: ds[ten]})


# Kiểm tra QC và CV
kiem_tra_file(
    file_cv,
    khoa["SHA256_file_dau_vao"]
)

file_cp_qc = thu_muc_qc / "tong_hop_genome.json"

kiem_tra_file(
    file_cp_qc,
    qc["SHA256_bao_cao"]
)

cp_qc = doc_json(file_cp_qc)

assert cp_qc["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp_qc["So_NST"] == 22
assert cp_qc["Nguong_MAC"] == 5

mau = pd.read_csv(file_cv)

assert mau["SampleID"].is_unique
assert set(mau["CV_Fold"]) == set(range(1, 6))

so_mau_fold = {
    fold: int((mau["CV_Fold"] != fold).sum())
    for fold in range(1, 6)
}

cac_checkpoint = []
cac_file_diem = []
cac_file_snp = []

ket_qua_nst = []
ket_qua_fold = []

tong_snp = 0
tong_dung_luong = 0

so_snp_theo_fold = {}


def kiem_tra_mang(file_diem, so_snp):
    mang = np.load(
        file_diem,
        mmap_mode="r",
        allow_pickle=False
    )

    assert mang.shape == (so_snp, 21)
    assert mang.dtype == np.float64

    tong = np.zeros(21, dtype=np.float64)
    lon_nhat = np.zeros(21, dtype=np.float64)
    so_diem_0 = np.zeros(21, dtype=np.int64)

    for a in range(0, so_snp, kich_thuoc):
        b = min(a + kich_thuoc, so_snp)

        block = mang[a:b]

        assert np.isfinite(block).all()
        assert (block >= 0).all()
        assert (block <= gioi_han + 1e-12).all()

        # MI >= In ở cả 7 cấp
        assert (
            block[:, 2::3] + 1e-12
            >= block[:, 1::3]
        ).all()

        tong += block.sum(axis=0)

        lon_nhat = np.maximum(
            lon_nhat,
            block.max(axis=0)
        )

        so_diem_0 += (block == 0).sum(axis=0)

        del block

    del mang

    return tong, lon_nhat, so_diem_0


for fold in range(1, 6):
    tong_fold = 0

    tong_diem_fold = np.zeros(21)
    max_fold = np.zeros(21)

    diem_0_fold = np.zeros(
        21, dtype=np.int64
    )

    for nst in range(1, 23):
        # Kiểm tra danh sách SNP sau QC
        file_cp_nst = (
            thu_muc_qc / f"chr{nst}_checkpoint.json"
        )

        kiem_tra_file(
            file_cp_nst,
            cp_qc["SHA256_checkpoint"]
        )

        cp_nst = doc_json(file_cp_nst)

        assert cp_nst["NST"] == nst
        assert cp_nst["Nguong_MAC"] == 5

        so_snp = cp_nst["So_SNP_giu"][str(fold)]

        file_snp = (
            thu_muc_qc
            / f"chr{nst}_fold{fold}_mac5.txt"
        )

        kiem_tra_file(
            file_snp,
            cp_nst["SHA256_dau_ra"]
        )

        # Kiểm tra checkpoint AIM
        file_cp = (
            thu_muc
            / f"chr{nst}_fold{fold}_checkpoint.json"
        )

        file_diem = (
            thu_muc
            / f"chr{nst}_fold{fold}_diem_aim.npy"
        )

        cp = doc_json(file_cp)

        assert cp["NST"] == nst
        assert cp["Fold"] == fold

        assert cp["So_SNP"] == so_snp

        assert cp["So_ca_the"] == (
            so_mau_fold[fold]
        )

        assert cp["So_cot_diem"] == 21
        assert cp["Cot_diem"] == cot_diem
        assert cp["Kieu_du_lieu"] == "float64"
        assert cp["Trong_so_nhom"] == "Bang nhau"
        assert cp["Loc_lai_MAC_local"] is False

        assert cp["Thu_tu_SNP"] == (
            file_snp.relative_to(goc).as_posix()
        )

        for nhom in [
            "SHA256_nguon",
            "SHA256_script",
            "SHA256_dau_ra"
        ]:
            kiem_tra_hash(cp[nhom])

        for file in [
            file_snp, file_cv, file_khoa
        ]:
            kiem_tra_file(
                file,
                cp["SHA256_nguon"]
            )

        kiem_tra_file(
            file_diem,
            cp["SHA256_dau_ra"]
        )

        # Checkpoint pilot chr22 Fold 1
        if nst == 22 and fold == 1:
            sai_lech = cp["Sai_lech_toi_da"]

            assert set(sai_lech) == set(cot_diem[:6])

            assert all(
                0 <= x <= 1e-12
                for x in sai_lech.values()
            )

        else:
            assert cp["MAC_toi_thieu"] == 5
            assert cp["Kiem_tra_allele_count"] is True
            assert cp["Kiem_tra_MI_ge_In"] is True

        # Kiểm tra trực tiếp mảng điểm
        tong, lon_nhat, so_diem_0 = kiem_tra_mang(
            file_diem, so_snp
        )

        trung_binh = tong / so_snp

        diem_checkpoint = np.array([
            cp["Diem_trung_binh"][ten]
            for ten in cot_diem
        ])

        assert np.allclose(
            trung_binh,
            diem_checkpoint,
            atol=1e-12,
            rtol=0
        )

        for i, ten in enumerate(cot_diem):
            ket_qua_nst.append({
                "NST": nst,
                "Fold": fold,
                "Phuong_phap": ten,
                "So_SNP": so_snp,
                "Mean": float(trung_binh[i]),
                "Max": float(lon_nhat[i]),
                "So_SNP_diem_0": int(so_diem_0[i])
            })

        tong_fold += so_snp
        tong_snp += so_snp

        tong_diem_fold += tong

        max_fold = np.maximum(
            max_fold, lon_nhat
        )

        diem_0_fold += so_diem_0

        tong_dung_luong += file_diem.stat().st_size

        cac_checkpoint.append(file_cp)
        cac_file_diem.append(file_diem)
        cac_file_snp.append(file_snp)

    assert tong_fold == (
        qc["So_SNP_giu_theo_fold"][str(fold)]
    )

    so_snp_theo_fold[str(fold)] = tong_fold

    for i, ten in enumerate(cot_diem):
        ket_qua_fold.append({
            "Fold": fold,
            "Phuong_phap": ten,
            "So_SNP": tong_fold,
            "Mean": float(
                tong_diem_fold[i] / tong_fold
            ),
            "Max": float(max_fold[i]),
            "So_SNP_diem_0": int(diem_0_fold[i])
        })

    print(
        f"Fold {fold}: {tong_fold} SNP",
        flush=True
    )

assert len(cac_checkpoint) == 110
assert len(cac_file_diem) == 110
assert len(cac_file_snp) == 110

assert tong_snp == sum(
    qc["So_SNP_giu_theo_fold"].values()
)

assert len(ket_qua_nst) == 110 * 21
assert len(ket_qua_fold) == 5 * 21

# Lưu thống kê
df_nst = pd.DataFrame(ket_qua_nst)
df_fold = pd.DataFrame(ket_qua_fold)

file_nst = thu_muc / "tong_hop_diem_theo_nst.csv"
file_fold = thu_muc / "tong_hop_diem_theo_fold.csv"

for df, file in [
    (df_nst, file_nst),
    (df_fold, file_fold)
]:
    file_tam = file.with_name(file.name + ".tmp")

    df.to_csv(file_tam, index=False)
    file_tam.replace(file)

# Checkpoint toàn genome
ghi_json(
    thu_muc / "tong_hop_genome.json",
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "So_NST": 22,
        "So_fold": 5,
        "So_to_hop": len(cac_checkpoint),
        "So_SNP_theo_fold": so_snp_theo_fold,
        "Tong_luot_SNP": tong_snp,
        "So_cot_diem": 21,
        "Tong_gia_tri_diem": tong_snp * 21,
        "Cot_diem": cot_diem,
        "Kieu_du_lieu": "float64",
        "MAC_toi_thieu": 5,
        "Loc_lai_MAC_local": False,
        "Kiem_tra_MI_ge_In": True,
        "Loc_theo_diem_AIM": False,
        "Dung_luong_byte": tong_dung_luong,
        "SHA256_nguon": bam_cac_file([
            file_khoa, file_cv, file_cp_qc
        ]),
        "SHA256_checkpoint": bam_cac_file(
            cac_checkpoint
        ),
        "SHA256_danh_sach_SNP": {
            p.relative_to(goc).as_posix():
            hash_da_kiem_tra[
                p.relative_to(goc).as_posix()
            ]
            for p in cac_file_snp
        },
        "SHA256_mang_diem": {
            p.relative_to(goc).as_posix():
            hash_da_kiem_tra[
                p.relative_to(goc).as_posix()
            ]
            for p in cac_file_diem
        },
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_nst, file_fold
        ])
    }
)

print("\nSố tổ hợp:", len(cac_checkpoint))
print("Tổng lượt SNP:", tong_snp)
print("Tổng giá trị điểm:", tong_snp * 21)

print(
    "Dung lượng GiB:",
    round(tong_dung_luong / 1024**3, 4)
)

print("\nDiem trung binh theo fold")

print(
    df_fold.pivot(
        index="Phuong_phap",
        columns="Fold",
        values="Mean"
    ).reindex(cot_diem).round(8).to_string()
)
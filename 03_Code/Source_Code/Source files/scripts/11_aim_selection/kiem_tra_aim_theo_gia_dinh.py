"""
Kiểm tra độ nhạy của AIM Scoring khi chỉ giữ
một cá thể đại diện cho mỗi nhóm gia đình.

Tần suất ALT allele:

    p_i = (n01_i + 2 * n11_i) / (2 * N_i)

GST:

    p_tb = sum(p_i) / K

    GST = Var(p_i) / (p_tb * (1 - p_tb))

Informativeness:

    H(p) = -p * ln(p) - (1 - p) * ln(1 - p)

    In = H(p_tb) - sum(H(p_i)) / K

Mutual Information:

    q_ig = n_ig / N_i

    q_tb_g = sum(q_ig) / K

    H(q) = -sum(q_g * ln(q_g))

    MI = H(q_tb) - sum(H(q_i)) / K

Minor Allele Count:

    MAC = min(ALT_CT, REF_CT)

Trong đó:
    N_i: Số cá thể đại diện thuộc nhóm i.
    K: Số Population hoặc Superpopulation.
    n00, n01, n11: Số genotype 0/0, 0/1, 1/1.
    p_i: Tần suất ALT allele của nhóm i.
    q_ig: Tần suất genotype g trong nhóm i.

Quy ước:
    0 * ln(0) = 0.
    GST của SNP monomorphic được đặt bằng 0.

Sử dụng trọng số bằng nhau giữa các nhóm.
Gộp genotype count khi tính Superpopulation.
Giữ nguyên danh sách SNP sau QC của Training Fold 1.
Không lọc lại MAC trên tập đại diện.
"""

from pathlib import Path
import subprocess
import math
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

nst = 22
fold = 1

aim = goc / "data/processed/aim_selection"

thu_muc_pop = dau_ra / f"theo_population/chr{nst}_fold{fold}"
thu_muc_count = aim / f"genotype_counts/chr{nst}_fold{fold}"

thu_muc = aim / f"theo_gia_dinh/chr{nst}_fold{fold}"
thu_muc.mkdir(parents=True, exist_ok=True)

pfile = genome / f"chr{nst}_train_gon"

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

file_cp_mi = aim / "mi" / f"chr{nst}_fold{fold}_checkpoint.json"
cp_mi = doc_json(file_cp_mi)

assert cp_mi["NST"] == nst
assert cp_mi["Fold"] == fold

hash_nguon = {}


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        if ten not in hash_nguon:
            hash_nguon[ten] = tinh_sha256(goc / ten)

        assert hash_nguon[ten] == ma_bam, ten


for nhom in [
    "SHA256_nguon",
    "SHA256_genotype_count",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    kiem_tra_hash(cp_mi[nhom])

file_cv = splits / "cv_folds.csv"
file_pop = thu_muc_pop / "tong_hop_maf_population.json"

file_snp = (
    dau_ra / "mac5_khao_sat"
    / f"chr{nst}_fold{fold}_mac5.txt"
)

file_mi = aim / "mi" / f"chr{nst}_fold{fold}_mi.csv"

for file in [
    file_cv, file_pop, file_snp,
    file_mi, file_khoa, plink,
    pfile.with_suffix(".pgen"),
    pfile.with_suffix(".pvar"),
    pfile.with_suffix(".psam")
]:
    assert file.relative_to(goc).as_posix() in hash_nguon

# Kiểm tra nguồn đại diện gia đình từ Phần 6
bao_cao_pop = doc_json(file_pop)

file_cp_dai_dien = (
    thu_muc_pop / "dai_dien_gia_dinh_checkpoint.json"
)

ten = file_cp_dai_dien.relative_to(goc).as_posix()

cac_hash = [
    d[ten]
    for d in bao_cao_pop.values()
    if isinstance(d, dict) and ten in d
]

assert cac_hash

for ma_bam in cac_hash:
    kiem_tra_hash({ten: ma_bam})

cp_dai_dien = doc_json(file_cp_dai_dien)

kiem_tra_hash(cp_dai_dien["SHA256_dau_vao"])
kiem_tra_hash(cp_dai_dien["SHA256_dau_ra"])

file_keep_dai_dien = (
    thu_muc_pop / "dai_dien_gia_dinh.keep"
)

file_acount_dai_dien = (
    thu_muc_pop / "dai_dien_gia_dinh.acount"
)

for file in [file_keep_dai_dien, file_acount_dai_dien]:
    assert file.relative_to(goc).as_posix() in hash_nguon

# Training Fold 1
mau = pd.read_csv(file_cv)

mau = mau.loc[mau["CV_Fold"] != fold].copy()

assert mau["SampleID"].is_unique
assert len(mau) == cp_mi["So_ca_the"]
assert not mau[
    ["SampleID", "Population",
     "Superpopulation", "FamilyGroupFinal"]
].isna().any().any()

assert (
    mau.groupby("FamilyGroupFinal")["Population"]
    .nunique().max() == 1
)

dai_dien = (
    mau.sort_values("SampleID")
    .drop_duplicates("FamilyGroupFinal")
    .copy()
)

assert dai_dien["FamilyGroupFinal"].is_unique

with file_keep_dai_dien.open(encoding="utf-8") as f:
    assert f.readline().split() == ["#FID", "IID"]
    ds = [dong.split() for dong in f if dong.strip()]

assert all(fid == iid for fid, iid in ds)
assert len(ds) == len(dai_dien)
assert {iid for fid, iid in ds} == set(dai_dien["SampleID"])

assert len(dai_dien) == cp_dai_dien["So_ca_the"]

cac_pop = sorted(mau["Population"].unique())
cac_sieu_pop = sorted(mau["Superpopulation"].unique())

assert len(cac_pop) == 26
assert len(cac_sieu_pop) == 5

# Danh sách SNP cần tính điểm
bang_snp = pd.read_csv(
    file_mi,
    usecols=["VariantID", "REF", "ALT", "MAC"]
)

so_snp = len(bang_snp)

assert so_snp == cp_mi["So_SNP_tinh_diem"]
assert bang_snp["VariantID"].is_unique

with file_snp.open(encoding="utf-8") as f:
    danh_sach_snp = [
        dong.strip() for dong in f if dong.strip()
    ]

assert danh_sach_snp == bang_snp["VariantID"].tolist()

khoa_snp = bang_snp[
    ["VariantID", "REF", "ALT"]
].to_numpy()

cot_genotype = [
    "HOM_REF_CT",
    "HET_REF_ALT1_CT",
    "HOM_ALT1_CT"
]


def doc_genotype_count(file, so_ca_the):
    df = pd.read_csv(file, sep=r"\s+")

    df = df.rename(columns={"#CHROM": "CHROM"})

    assert len(df) == so_snp
    assert (df["CHROM"] == nst).all()

    assert np.array_equal(
        df[["ID", "REF", "ALT"]].to_numpy(),
        khoa_snp
    )

    assert (df["MISSING_CT"] == 0).all()
    assert (df["OBS_CT"] == so_ca_the).all()

    assert all(
        pd.api.types.is_integer_dtype(df[cot])
        for cot in cot_genotype
    )

    dem = df[cot_genotype].to_numpy(dtype=np.int32)

    assert (dem >= 0).all()
    assert (dem.sum(axis=1) == so_ca_the).all()

    return dem


genotype_26 = np.zeros(
    (26, so_snp, 3),
    dtype=np.int32
)

genotype_5 = np.zeros(
    (5, so_snp, 3),
    dtype=np.int32
)

cac_dong = []
cac_file_dau_ra = []

for i, pop in enumerate(cac_pop):
    mau_pop = mau.loc[mau["Population"] == pop]

    dai_dien_pop = dai_dien.loc[
        dai_dien["Population"] == pop
    ]

    so_mau = len(mau_pop)
    so_dai_dien = len(dai_dien_pop)

    assert 0 < so_dai_dien <= so_mau

    sieu_pop = mau_pop["Superpopulation"].unique()

    assert len(sieu_pop) == 1

    j = cac_sieu_pop.index(sieu_pop[0])

    file_day_du = thu_muc_count / f"{pop}.gcount"

    assert file_day_du.relative_to(goc).as_posix() in hash_nguon

    dem_day_du = doc_genotype_count(
        file_day_du, so_mau
    )

    if so_dai_dien == so_mau:
        dem = dem_day_du

    else:
        file_keep = thu_muc / f"{pop}_dai_dien.keep"

        ids = sorted(dai_dien_pop["SampleID"])

        with file_keep.open(
            "w", encoding="utf-8", newline="\n"
        ) as f:
            f.write("#FID\tIID\n")

            for iid in ids:
                f.write(f"{iid}\t{iid}\n")

        file_count = (
            thu_muc / f"{pop}_dai_dien.gcount"
        )

        lenh = [
            str(plink),
            "--pfile", str(pfile),
            "--keep", str(file_keep),
            "--extract", str(file_snp),
            "--geno-counts",
            "cols=chrom,ref,alt,homref,refalt1,homalt1,missing,nobs",
            "--threads", "4",
            "--memory", "2048",
            "--out", str(thu_muc / f"{pop}_dai_dien")
        ]

        subprocess.run(
            lenh,
            check=True,
            stdout=subprocess.DEVNULL
        )

        dem = doc_genotype_count(
            file_count, so_dai_dien
        )

        cac_file_dau_ra.extend([
            file_keep, file_count
        ])

    # Đại diện là tập con của Training Population
    assert (dem <= dem_day_du).all()

    genotype_26[i] = dem
    genotype_5[j] += dem

    cac_dong.append([
        pop, so_mau, so_dai_dien
    ])

# Kiểm tra genotype count của tập đại diện
genotype_tong = genotype_26.sum(axis=0)

assert np.array_equal(
    genotype_tong,
    genotype_5.sum(axis=0)
)

assert (
    genotype_tong.sum(axis=1) == len(dai_dien)
).all()

alt_count = (
    genotype_tong[:, 1]
    + 2 * genotype_tong[:, 2]
)

mac_dai_dien = np.minimum(
    alt_count,
    2 * len(dai_dien) - alt_count
)

assert (
    mac_dai_dien <= bang_snp["MAC"].to_numpy()
).all()

# Đối chiếu allele count đã tính ở Phần 6
acount = pd.read_csv(
    file_acount_dai_dien,
    sep=r"\s+"
)

acount = acount.loc[
    acount["ID"].isin(danh_sach_snp)
]

assert len(acount) == so_snp

assert np.array_equal(
    acount[["ID", "REF", "ALT"]].to_numpy(),
    khoa_snp
)

assert (
    acount["OBS_CT"] == 2 * len(dai_dien)
).all()

assert np.array_equal(
    acount["ALT1_CT"].to_numpy(),
    alt_count
)


def entropy(p, axis):
    log_p = np.zeros_like(p)

    np.log(
        p,
        out=log_p,
        where=(p > 0)
    )

    return -(p * log_p).sum(axis=axis)


def tinh_diem(genotype):
    so_nhom = genotype.shape[0]
    so_snp = genotype.shape[1]

    assert so_nhom > 1

    ket_qua = np.zeros(
        (so_snp, 3),
        dtype=np.float64
    )

    kich_thuoc = 50000

    for a in range(0, so_snp, kich_thuoc):
        b = min(a + kich_thuoc, so_snp)

        dem = genotype[:, a:b, :]
        tong = dem.sum(axis=2)

        assert (tong > 0).all()

        q = dem / tong[:, :, None]

        # GST
        p = (q[:, :, 1] + 2 * q[:, :, 2]) / 2
        p_tb = p.mean(axis=0)

        mau_so = p_tb * (1 - p_tb)

        gst = np.divide(
            p.var(axis=0),
            mau_so,
            out=np.zeros_like(p_tb),
            where=(mau_so > 0)
        )

        # Informativeness
        af = np.stack([1 - p, p], axis=2)
        af_tb = af.mean(axis=0)

        in_score = (
            entropy(af_tb, axis=1)
            - entropy(af, axis=2).mean(axis=0)
        )

        # Mutual Information
        q_tb = q.mean(axis=0)

        mi = (
            entropy(q_tb, axis=1)
            - entropy(q, axis=2).mean(axis=0)
        )

        assert (gst >= -1e-12).all()
        assert (gst <= 1 + 1e-12).all()

        assert (in_score >= -1e-12).all()
        assert (in_score <= math.log(2) + 1e-12).all()

        assert (mi >= -1e-12).all()
        assert (mi <= math.log(3) + 1e-12).all()

        assert (mi + 1e-12 >= in_score).all()

        ket_qua[a:b, 0] = np.clip(gst, 0, 1)
        ket_qua[a:b, 1] = np.clip(
            in_score, 0, math.log(2)
        )
        ket_qua[a:b, 2] = np.clip(
            mi, 0, math.log(3)
        )

    return ket_qua


# Kiểm tra công thức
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

diem_5 = tinh_diem(genotype_5)
diem_26 = tinh_diem(genotype_26)

bang_snp["MAC_dai_dien"] = mac_dai_dien

for i, pp in enumerate(["GST", "In", "MI"]):
    bang_snp[f"{pp}_5"] = diem_5[:, i]
    bang_snp[f"{pp}_26"] = diem_26[:, i]

cot_diem = [
    "GST_5", "GST_26",
    "In_5", "In_26",
    "MI_5", "MI_26"
]

assert np.isfinite(
    bang_snp[cot_diem].to_numpy()
).all()

assert np.allclose(
    bang_snp.loc[
        mac_dai_dien == 0, cot_diem
    ].to_numpy(),
    0,
    atol=1e-12
)

file_diem = (
    thu_muc / "chr22_fold1_diem_aim_dai_dien.csv"
)

file_tam = file_diem.with_name(
    file_diem.name + ".tmp"
)

bang_snp.to_csv(file_tam, index=False)
file_tam.replace(file_diem)

file_phan_bo = thu_muc / "phan_bo_mau_dai_dien.csv"

pd.DataFrame(
    cac_dong,
    columns=[
        "Population",
        "So_ca_the_training",
        "So_ca_the_dai_dien"
    ]
).to_csv(file_phan_bo, index=False)

cac_file_dau_ra.extend([
    file_diem, file_phan_bo
])

hash_nguon.update(
    bam_cac_file([file_cp_mi, file_cp_dai_dien])
)

ghi_json(
    thu_muc / "checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_ca_the_training": len(mau),
        "So_ca_the_dai_dien": len(dai_dien),
        "So_nhom_gia_dinh": (
            dai_dien["FamilyGroupFinal"].nunique()
        ),
        "So_SNP": so_snp,
        "So_SNP_MAC_dai_dien_0": int(
            (mac_dai_dien == 0).sum()
        ),
        "So_SNP_MAC_dai_dien_ge_5": int(
            (mac_dai_dien >= 5).sum()
        ),
        "Loc_lai_MAC": False,
        "Diem_trung_binh": (
            bang_snp[cot_diem].mean().to_dict()
        ),
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("Số cá thể Training:", len(mau))
print("Số cá thể đại diện:", len(dai_dien))
print("Số SNP:", so_snp)

print(
    "SNP MAC đại diện = 0:",
    int((mac_dai_dien == 0).sum())
)

print(
    "SNP MAC đại diện >= 5:",
    int((mac_dai_dien >= 5).sum())
)

print("\nDiem trung binh")

print(
    bang_snp[cot_diem].mean().to_string()
)
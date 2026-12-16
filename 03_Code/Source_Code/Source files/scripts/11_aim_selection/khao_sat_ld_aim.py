"""
Khảo sát LD và độ dư thừa thông tin của AIM.

1. Unphased r2:

    r = Cov(X, Y) / (SD(X) * SD(Y))

    r2 = r ** 2

    X, Y: Vector genotype của hai SNP.
    Genotype nhận giá trị 0, 1, 2.

2. Chọn SNP theo Top:

    k = ceil(N * ty_le)

    Union = GST hop In hop MI

    Majority = SNP thuộc ít nhất 2 tập Top

    Intersection = GST giao In giao MI

3. Jaccard Similarity:

    J(A, B) = |A giao B| / |A hop B|

4. Khoảng cách:

    d = abs(POS_A - POS_B)

5. Đồ thị LD:

    G = (V, E)

    V: Tập SNP.
    E: Cặp SNP có d <= cua_so và r2 >= nguong.

    So_SNP_co_lap = sum(degree_i == 0)

6. Greedy LD pruning:

    Sắp xếp SNP theo điểm ancestry giảm dần.
    Giữ SNP nếu chưa bị loại.
    Loại các SNP có cạnh LD với SNP vừa giữ.

    N_components <= N_greedy <= N_initial

7. So sánh LD giữa các nhóm:

    Delta_r2 = r2_group - r2_pooled

    MAE = mean(abs(Delta_r2))

    Cov(X, Y) = E[Cov(X, Y | G)]
                + Cov(E[X | G], E[Y | G])

Trong đó:
    G: Nhãn Superpopulation.

SNP monomorphic có r2 không xác định.
Không quy đổi r2 không xác định thành 0.

Khảo sát chr22, Training Fold 1.
Cửa sổ: 100, 200, 500 kb.
Ngưỡng r2: 0.2, 0.5, 0.8.
Không sử dụng Validation và Test.
Không áp dụng bộ lọc AIM chính thức.
"""

from pathlib import Path
from itertools import combinations
from tempfile import TemporaryDirectory
import math
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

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

ty_le_top = 0.01

cac_cua_so = [100, 200, 500]
cac_nguong = [0.2, 0.5, 0.8]

cua_so_max = max(cac_cua_so)
nguong_bao_cao = 0.1

sai_so = 1e-6
seed = 42

cac_sieu_pop = ["AFR", "AMR", "EAS", "EUR", "SAS"]
phuong_phap = ["GST_5", "In_5", "MI_5"]

aim = goc / "data/processed/aim_selection"
thu_muc_diem = aim / "diem_aim"

thu_muc = aim / f"ld/chr{nst}_fold{fold}_v2"
thu_muc.mkdir(parents=True, exist_ok=True)

hash_nguon = {}
cac_file_dau_ra = []
cac_lenh = {}


def kiem_tra_file(file, ds):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    assert hash_nguon[ten] == ds[ten], ten


def luu_csv(df, ten):
    file = thu_muc / ten

    file_tam = file.with_name(file.name + ".tmp")

    df.to_csv(file_tam, index=False)
    file_tam.replace(file)

    cac_file_dau_ra.append(file)

    return file


# Kiểm tra nguồn dữ liệu đã khóa
file_tong_hop = thu_muc_diem / "tong_hop_genome.json"

tong_hop = doc_json(file_tong_hop)

assert tong_hop["Trang_thai"] == "DA_KIEM_CHUNG"
assert tong_hop["So_to_hop"] == 110

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_cv = splits / "cv_folds.csv"

for file in [file_khoa, file_cv]:
    kiem_tra_file(file, tong_hop["SHA256_nguon"])

khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

file_cp_fold = dau_ra / f"tong_hop_maf_mac_fold{fold}.json"

kiem_tra_file(file_cp_fold, qc["SHA256_bao_cao"])

cp_fold = doc_json(file_cp_fold)

file_cp_mac = dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"

kiem_tra_file(
    file_cp_mac,
    cp_fold["SHA256_checkpoint_NST"]
)

cp_mac = doc_json(file_cp_mac)

assert cp_mac["NST"] == nst
assert cp_mac["Fold"] == fold

pfile = genome / f"chr{nst}_train_gon"

for file in [
    plink,
    pfile.with_suffix(".pgen"),
    pfile.with_suffix(".pvar"),
    pfile.with_suffix(".psam")
]:
    kiem_tra_file(file, cp_mac["SHA256_dau_vao"])


# Đọc bảng điểm AIM
file_cp = (
    thu_muc_diem
    / f"chr{nst}_fold{fold}_checkpoint.json"
)

kiem_tra_file(
    file_cp,
    tong_hop["SHA256_checkpoint"]
)

cp = doc_json(file_cp)

assert cp["NST"] == nst
assert cp["Fold"] == fold

file_diem = (
    thu_muc_diem
    / f"chr{nst}_fold{fold}_diem_aim.npy"
)

file_snp = goc / cp["Thu_tu_SNP"]

kiem_tra_file(
    file_diem,
    tong_hop["SHA256_mang_diem"]
)

kiem_tra_file(
    file_snp,
    tong_hop["SHA256_danh_sach_SNP"]
)

ds_snp = pd.read_csv(
    file_snp,
    header=None,
    names=["VariantID"],
    dtype=str
)

so_snp = len(ds_snp)

assert so_snp == cp["So_SNP"]
assert ds_snp["VariantID"].is_unique

mang = np.load(
    file_diem,
    mmap_mode="r",
    allow_pickle=False
)

assert mang.shape == (so_snp, 21)
assert mang.dtype == np.float64


# Top 1% của ba phương pháp
k = math.ceil(so_snp * ty_le_top)

mat_na = {}
nguong_diem = {}

for ten in phuong_phap:
    diem = mang[:, cp["Cot_diem"].index(ten)]

    nguong = np.partition(
        diem, so_snp - k
    )[so_snp - k]

    mat_na[ten] = diem >= nguong

    ds_snp[ten] = diem

    nguong_diem[ten] = float(nguong)

del diem
del mang

so_phuong_phap = np.sum(
    list(mat_na.values()),
    axis=0
)

ung_vien = ds_snp.loc[
    so_phuong_phap >= 1
].copy()

for ten in phuong_phap:
    ung_vien[f"Top_{ten}"] = mat_na[ten][
        so_phuong_phap >= 1
    ]

so_union = len(ung_vien)
so_majority = int((so_phuong_phap >= 2).sum())
so_intersection = int((so_phuong_phap == 3).sum())

ket_qua_top = []

for a, b in combinations(phuong_phap, 2):
    giao = int((mat_na[a] & mat_na[b]).sum())
    hop = int((mat_na[a] | mat_na[b]).sum())

    ket_qua_top.append({
        "Phuong_phap_A": a,
        "Phuong_phap_B": b,
        "So_SNP_A": int(mat_na[a].sum()),
        "So_SNP_B": int(mat_na[b].sum()),
        "Giao": giao,
        "Hop": hop,
        "Jaccard": giao / hop
    })

df_top = pd.DataFrame(ket_qua_top)

luu_csv(df_top, "jaccard_top1.csv")


# Đọc vị trí và allele từ PVAR
tap_id = set(ung_vien["VariantID"])
thong_tin_snp = {}

with pfile.with_suffix(".pvar").open(
    encoding="utf-8"
) as f:

    for dong in f:
        if dong.startswith("#"):
            continue

        chrom, pos, vid, ref, alt = dong.split()[:5]

        if vid not in tap_id:
            continue

        assert int(chrom) == nst
        assert vid not in thong_tin_snp
        assert ref in {"A", "C", "G", "T"}
        assert alt in {"A", "C", "G", "T"}
        assert ref != alt

        thong_tin_snp[vid] = (
            int(pos), ref, alt
        )

assert set(thong_tin_snp) == tap_id

ung_vien["POS"] = [
    thong_tin_snp[vid][0]
    for vid in ung_vien["VariantID"]
]

ung_vien = ung_vien.sort_values(
    ["POS", "VariantID"]
).reset_index(drop=True)

ids = ung_vien["VariantID"].to_numpy()
vi_tri = ung_vien["POS"].to_numpy()

assert len(np.unique(vi_tri)) == so_union

chi_so_snp = {
    vid: i for i, vid in enumerate(ids)
}

luu_csv(ung_vien, "ung_vien_top1.csv")

file_extract = thu_muc / "union_top1.txt"

file_extract.write_text(
    "\n".join(ids) + "\n",
    encoding="utf-8"
)

cac_file_dau_ra.append(file_extract)


# Training Fold 1
cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique

mau = cv.loc[cv["CV_Fold"] != fold].copy()

assert len(mau) == cp["So_ca_the"]
assert len(mau) == cp_mac["So_ca_the"]

assert sorted(
    mau["Superpopulation"].unique()
) == cac_sieu_pop

cac_nhom_mau = {
    "Gop": set(mau["SampleID"])
}

for sp in cac_sieu_pop:
    cac_nhom_mau[sp] = set(
        mau.loc[
            mau["Superpopulation"] == sp,
            "SampleID"
        ]
    )

assert sum(
    len(cac_nhom_mau[sp])
    for sp in cac_sieu_pop
) == len(mau)


def tao_keep(ten, tap_mau):
    file = thu_muc / f"{ten}.keep"

    with file.open(
        "w", encoding="utf-8", newline="\n"
    ) as f:

        f.write("#FID\tIID\n")

        for iid in sorted(tap_mau):
            f.write(f"{iid}\t{iid}\n")

    cac_file_dau_ra.append(file)

    return file


cac_file_keep = {
    ten: tao_keep(ten, tap_mau)
    for ten, tap_mau in cac_nhom_mau.items()
}


def chay_plink(lenh, ten):
    cac_lenh[ten] = lenh

    subprocess.run(
        lenh,
        check=True,
        stdout=subprocess.DEVNULL
    )


# Xuất genotype của tập Union một lần
with TemporaryDirectory(
    prefix="tam_genotype_",
    dir=thu_muc
) as tam:

    prefix = Path(tam) / "genotype_union"

    lenh = [
        str(plink),
        "--pfile", str(pfile),
        "--keep", str(cac_file_keep["Gop"]),
        "--extract", str(file_extract),
        "--export", "A",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(prefix)
    ]

    chay_plink(lenh, "Export")

    raw = pd.read_csv(
        prefix.with_suffix(".raw"),
        sep=r"\s+"
    )

    raw = raw.rename(columns={"#FID": "FID"})

    assert raw["IID"].is_unique
    assert len(raw) == len(mau)
    assert set(raw["IID"]) == cac_nhom_mau["Gop"]

    assert (
        raw["FID"].astype(str)
        == raw["IID"].astype(str)
    ).all()

    # PLINK 2 --export A mặc định đếm REF allele
    cot_genotype = [
        f"{vid}_{thong_tin_snp[vid][1]}"
        for vid in ids
    ]

    assert set(raw.columns[6:]) == set(cot_genotype)

    genotype = raw[cot_genotype].to_numpy(
        dtype=np.float64
    ).T.copy()

    assert genotype.shape == (
        so_union, len(mau)
    )

    assert np.isin(
        genotype, [0, 1, 2]
    ).all()

    thu_tu_mau = raw["IID"].to_numpy()

    file_log_export = thu_muc / "genotype_union.log"

    shutil.copy2(
        prefix.with_suffix(".log"),
        file_log_export
    )

    cac_file_dau_ra.append(file_log_export)

    del raw


# Tạo toàn bộ cặp SNP trong cửa sổ 500 kb
gioi_han = np.searchsorted(
    vi_tri,
    vi_tri + cua_so_max * 1000,
    side="right"
)

so_cap_moi_snp = (
    gioi_han - np.arange(so_union) - 1
)

cap_a = np.repeat(
    np.arange(so_union),
    so_cap_moi_snp
)

cap_b = np.concatenate([
    np.arange(i + 1, gioi_han[i])
    for i in range(so_union)
])

assert len(cap_a) == len(cap_b)
assert (cap_a < cap_b).all()

khoang_cach = vi_tri[cap_b] - vi_tri[cap_a]

assert (khoang_cach <= cua_so_max * 1000).all()

ma_cap = cap_a * so_union + cap_b

assert (np.diff(ma_cap) > 0).all()


def tinh_r2_numpy(mask_mau):
    x = genotype[:, mask_mau].copy()

    x -= x.mean(axis=1, keepdims=True)

    chuan = np.sqrt(
        np.einsum("ij,ij->i", x, x)
    )

    da_hinh = chuan > 0

    np.divide(
        x,
        chuan[:, None],
        out=x,
        where=da_hinh[:, None]
    )

    r2 = np.full(
        len(cap_a),
        np.nan,
        dtype=np.float64
    )

    kich_thuoc = 1024

    for a in range(0, len(cap_a), kich_thuoc):
        b = min(a + kich_thuoc, len(cap_a))

        i = cap_a[a:b]
        j = cap_b[a:b]

        hop_le = da_hinh[i] & da_hinh[j]

        r = np.einsum(
            "ij,ij->i",
            x[i],
            x[j]
        )

        r2[a:b] = np.where(
            hop_le,
            np.clip(r ** 2, 0, 1),
            np.nan
        )

    return r2, da_hinh


def tinh_ld_plink(ten):
    prefix = thu_muc / f"ld_{ten}"

    lenh = [
        str(plink),
        "--pfile", str(pfile),
        "--keep", str(cac_file_keep[ten]),
        "--extract", str(file_extract),
        "--r2-unphased", "cols=chrom,pos,id",
        "--ld-window", "999999",
        "--ld-window-kb", str(cua_so_max),
        "--ld-window-r2", str(nguong_bao_cao),
        "--threads", "4",
        "--memory", "2048",
        "--out", str(prefix)
    ]

    chay_plink(lenh, ten)

    file_ld = prefix.with_suffix(".vcor")
    file_log = prefix.with_suffix(".log")

    cac_file_dau_ra.extend([
        file_ld, file_log
    ])

    ld = pd.read_csv(
        file_ld,
        sep=r"\s+"
    )

    ld = ld.rename(
        columns={"#CHROM_A": "CHROM_A"}
    )

    assert (ld["CHROM_A"] == nst).all()
    assert (ld["CHROM_B"] == nst).all()

    assert ld["ID_A"].isin(ids).all()
    assert ld["ID_B"].isin(ids).all()

    i = ld["ID_A"].map(chi_so_snp).to_numpy(
        dtype=np.int64
    )

    j = ld["ID_B"].map(chi_so_snp).to_numpy(
        dtype=np.int64
    )

    assert (i != j).all()

    assert np.array_equal(
        vi_tri[i],
        ld["POS_A"].to_numpy()
    )

    assert np.array_equal(
        vi_tri[j],
        ld["POS_B"].to_numpy()
    )

    ma = (
        np.minimum(i, j) * so_union
        + np.maximum(i, j)
    )

    assert len(np.unique(ma)) == len(ma)

    hang = np.searchsorted(ma_cap, ma)

    assert (hang < len(ma_cap)).all()
    assert np.array_equal(ma_cap[hang], ma)

    r2 = ld["UNPHASED_R2"].to_numpy()

    assert np.isfinite(r2).all()
    assert (r2 >= nguong_bao_cao - sai_so).all()
    assert (r2 <= 1).all()

    return ld, hang, r2


def kiem_tra_ld(ten, r2_numpy, da_hinh):
    ld, hang, r2_plink = tinh_ld_plink(ten)

    r2_doi_chieu = r2_numpy[hang]

    assert np.isfinite(r2_doi_chieu).all()

    sai_lech = np.abs(
        r2_plink - r2_doi_chieu
    )

    assert (sai_lech <= sai_so).all()

    da_bao_cao = np.zeros(
        len(cap_a),
        dtype=bool
    )

    da_bao_cao[hang] = True

    # Phát hiện cặp LD cao bị bỏ sót
    bat_buoc = (
        r2_numpy > nguong_bao_cao + sai_so
    )

    thieu = bat_buoc & ~da_bao_cao

    assert not thieu.any(), (
        ten,
        "Thiếu cặp LD",
        int(thieu.sum())
    )

    # Phát hiện cặp không đạt ngưỡng nhưng được báo cáo
    thua = (
        da_bao_cao
        & (r2_numpy < nguong_bao_cao - sai_so)
    )

    assert not thua.any()

    sat_nguong = (
        np.abs(r2_numpy - nguong_bao_cao)
        <= sai_so
    )

    ket_qua = {
        "Nhom": ten,
        "So_ca_the": len(cac_nhom_mau[ten]),
        "So_SNP_da_hinh": int(da_hinh.sum()),
        "So_SNP_monomorphic": int((~da_hinh).sum()),
        "So_cap_500kb": len(cap_a),
        "So_cap_r2_xac_dinh": int(
            np.isfinite(r2_numpy).sum()
        ),
        "So_cap_PLINK": len(ld),
        "So_cap_thieu": int(thieu.sum()),
        "So_cap_thua": int(thua.sum()),
        "So_cap_sat_nguong": int(sat_nguong.sum()),
        "Sai_lech_max": float(
            sai_lech.max()
        ) if len(sai_lech) else 0.0
    }

    if ten == "Gop":
        ld["R2_numpy"] = r2_doi_chieu

        luu_csv(ld, "ld_gop_da_kiem_chung.csv")

    return ket_qua, da_bao_cao


# So sánh LD trên toàn bộ 6 tập mẫu
ket_qua_kiem_tra = []

cac_r2 = {}

for ten, tap_mau in cac_nhom_mau.items():
    mask_mau = np.isin(
        thu_tu_mau,
        list(tap_mau)
    )

    assert int(mask_mau.sum()) == len(tap_mau)

    r2, da_hinh = tinh_r2_numpy(mask_mau)

    ket_qua, da_bao_cao = kiem_tra_ld(
        ten, r2, da_hinh
    )

    cac_r2[ten] = r2
    ket_qua_kiem_tra.append(ket_qua)

    if ten == "Gop":
        bao_cao_gop = da_bao_cao.copy()

    print(
        f"{ten}: {ket_qua['So_cap_PLINK']} cặp LD, "
        f"sai lệch max {ket_qua['Sai_lech_max']:.3e}",
        flush=True
    )

df_kiem_tra = pd.DataFrame(ket_qua_kiem_tra)

luu_csv(df_kiem_tra, "kiem_tra_ld_numpy.csv")

r2_gop = cac_r2["Gop"]

assert np.isfinite(r2_gop).all()


# Khảo sát riêng 50 cặp cách nhau 50-500 kb
rng = np.random.default_rng(seed)

tap_khao_sat = np.flatnonzero(
    khoang_cach >= 50000
)

assert len(tap_khao_sat) >= 50

mau_50 = rng.choice(
    tap_khao_sat,
    size=50,
    replace=False
)

# Bổ sung cặp LD cao cách nhau nhiều variant
tap_ld_xa = np.flatnonzero(
    (cap_b - cap_a > 10)
    & (khoang_cach >= 50000)
    & (r2_gop > nguong_bao_cao + sai_so)
)

mau_bo_sung = rng.choice(
    tap_ld_xa,
    size=min(50, len(tap_ld_xa)),
    replace=False
)

mau_kiem_tra = np.unique(
    np.concatenate([mau_50, mau_bo_sung])
)

df_mau = pd.DataFrame({
    "ID_A": ids[cap_a[mau_kiem_tra]],
    "ID_B": ids[cap_b[mau_kiem_tra]],
    "Khoang_cach_bp": khoang_cach[mau_kiem_tra],
    "Chenh_lech_vi_tri_variant": (
        cap_b[mau_kiem_tra]
        - cap_a[mau_kiem_tra]
    ),
    "R2_numpy": r2_gop[mau_kiem_tra],
    "PLINK_bao_cao": bao_cao_gop[mau_kiem_tra]
})

luu_csv(df_mau, "mau_kiem_tra_ld.csv")


# Greedy pruning ưu tiên điểm ancestry
def greedy(do_thi, diem):
    thu_tu = np.lexsort((ids, -diem))

    bi_chan = np.zeros(
        so_union,
        dtype=bool
    )

    giu = np.zeros(
        so_union,
        dtype=bool
    )

    for i in thu_tu:
        if bi_chan[i]:
            continue

        giu[i] = True
        bi_chan[i] = True

        hang_xom = do_thi.indices[
            do_thi.indptr[i]:
            do_thi.indptr[i + 1]
        ]

        bi_chan[hang_xom] = True

    assert bi_chan.all()

    return giu


# Khảo sát lưới 3 x 3 trên LD gộp
ket_qua_luoi = []
ket_qua_jaccard_sau = []

for cua_so in cac_cua_so:
    for nguong in cac_nguong:

        mask = (
            (khoang_cach <= cua_so * 1000)
            & (r2_gop >= nguong)
        )

        a = cap_a[mask]
        b = cap_b[mask]

        # Đồ thị vô hướng, gồm cả SNP cô lập
        do_thi = csr_matrix(
            (
                np.ones(2 * len(a), dtype=np.uint8),
                (
                    np.concatenate([a, b]),
                    np.concatenate([b, a])
                )
            ),
            shape=(so_union, so_union)
        )

        bac = np.diff(do_thi.indptr)

        so_co_lap = int((bac == 0).sum())

        so_thanh_phan, nhan = connected_components(
            do_thi,
            directed=False
        )

        kich_thuoc = np.bincount(nhan)

        ket_qua = {
            "Cua_so_kb": cua_so,
            "Nguong_r2": nguong,
            "So_cap_LD": len(a),
            "So_SNP_co_LD": int((bac > 0).sum()),
            "So_SNP_co_lap": so_co_lap,
            "So_thanh_phan": int(so_thanh_phan),
            "Thanh_phan_lon_nhat": int(
                kich_thuoc.max()
            )
        }

        assert do_thi.nnz == 2 * len(a)

        assert (
            ket_qua["So_SNP_co_LD"]
            + so_co_lap == so_union
        )

        cac_tap_giu = {}

        for pp in phuong_phap:
            diem = ung_vien[pp].to_numpy()

            giu = greedy(do_thi, diem)

            # Không còn cạnh giữa các SNP được giữ
            assert not (giu[a] & giu[b]).any()

            # SNP cô lập phải được giữ
            assert giu[bac == 0].all()

            so_giu = int(giu.sum())

            assert (
                so_thanh_phan
                <= so_giu
                <= so_union
            )

            cac_tap_giu[pp] = giu

            ket_qua[f"Giu_{pp}"] = so_giu
            ket_qua[f"Loai_{pp}"] = so_union - so_giu

        for pp_a, pp_b in combinations(phuong_phap, 2):
            x = cac_tap_giu[pp_a]
            y = cac_tap_giu[pp_b]

            giao = int((x & y).sum())
            hop = int((x | y).sum())

            ket_qua_jaccard_sau.append({
                "Cua_so_kb": cua_so,
                "Nguong_r2": nguong,
                "Phuong_phap_A": pp_a,
                "Phuong_phap_B": pp_b,
                "Giao": giao,
                "Hop": hop,
                "Jaccard": giao / hop
            })

        ket_qua_luoi.append(ket_qua)

df_luoi = pd.DataFrame(ket_qua_luoi)

assert len(df_luoi) == 9

luu_csv(df_luoi, "khao_sat_luoi_ld.csv")

luu_csv(
    pd.DataFrame(ket_qua_jaccard_sau),
    "jaccard_sau_greedy.csv"
)


# So sánh LD gộp với LD trong từng Superpopulation
ket_qua_sieu_pop = []

for sp in cac_sieu_pop:
    r2_local = cac_r2[sp]

    hop_le = (
        np.isfinite(r2_gop)
        & np.isfinite(r2_local)
    )

    assert hop_le.any()

    a = r2_gop[hop_le]
    b = r2_local[hop_le]

    delta = b - a

    ld_cao = (
        (a >= nguong_bao_cao)
        | (b >= nguong_bao_cao)
    )

    ket_qua = {
        "Superpopulation": sp,
        "So_ca_the": len(cac_nhom_mau[sp]),
        "So_cap_so_sanh": int(hop_le.sum()),
        "So_cap_r2_khong_xac_dinh": int(
            (~hop_le).sum()
        ),
        "Mean_r2_gop": float(a.mean()),
        "Mean_r2_local": float(b.mean()),
        "Delta_mean": float(delta.mean()),
        "MAE": float(np.abs(delta).mean()),
        "MAE_cap_LD_cao": float(
            np.abs(delta[ld_cao]).mean()
        ) if ld_cao.any() else None
    }

    for nguong in cac_nguong:
        mask_gop = a >= nguong
        mask_local = b >= nguong

        giao = int((mask_gop & mask_local).sum())
        hop = int((mask_gop | mask_local).sum())

        ket_qua[f"So_cap_gop_{nguong}"] = int(
            mask_gop.sum()
        )

        ket_qua[f"So_cap_local_{nguong}"] = int(
            mask_local.sum()
        )

        ket_qua[f"Jaccard_{nguong}"] = (
            giao / hop if hop else None
        )

    ket_qua_sieu_pop.append(ket_qua)

df_sieu_pop = pd.DataFrame(ket_qua_sieu_pop)

luu_csv(df_sieu_pop, "so_sanh_ld_sieu_population.csv")


# Kiểm tra ba SNP có GST giống nhau
snp_kiem_tra = [
    "22:36290062:A:G",
    "22:36290079:T:C",
    "22:36290113:T:C"
]

cac_cap_kiem_tra = []

for id_a, id_b in combinations(snp_kiem_tra, 2):
    i, j = sorted([
        chi_so_snp[id_a],
        chi_so_snp[id_b]
    ])

    ma = i * so_union + j

    hang = np.searchsorted(ma_cap, ma)

    assert hang < len(ma_cap)
    assert ma_cap[hang] == ma

    dong = {
        "ID_A": ids[i],
        "ID_B": ids[j]
    }

    for ten in cac_nhom_mau:
        dong[ten] = cac_r2[ten][hang]

    cac_cap_kiem_tra.append(dong)

df_ba_snp = pd.DataFrame(cac_cap_kiem_tra)

luu_csv(df_ba_snp, "ld_ba_snp_khao_sat.csv")


# Checkpoint
hash_nguon.update(
    bam_cac_file([file_tong_hop])
)

ghi_json(
    thu_muc / "checkpoint_ld.json",
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "NST": nst,
        "Fold": fold,
        "So_ca_the": len(mau),
        "So_SNP_sau_QC": so_snp,
        "Top_pct": ty_le_top * 100,
        "Nguong_diem": nguong_diem,
        "So_SNP_top": {
            ten: int(mask.sum())
            for ten, mask in mat_na.items()
        },
        "Union": so_union,
        "Majority": so_majority,
        "Intersection": so_intersection,
        "LD_window": 999999,
        "Cua_so_kb": cac_cua_so,
        "Nguong_r2": cac_nguong,
        "R2_bao_cao": nguong_bao_cao,
        "Sai_so_doi_chieu": sai_so,
        "Seed": seed,
        "So_cap_500kb": len(cap_a),
        "So_cap_ld_xa": len(tap_ld_xa),
        "So_cap_kiem_tra_ngau_nhien": len(mau_50),
        "Kiem_tra_toan_bo_cap": True,
        "Greedy_khao_sat": True,
        "Ap_dung_bo_loc_chinh_thuc": False,
        "Lenh_PLINK": cac_lenh,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("\nTop 1%")

for ten, mask in mat_na.items():
    print(ten, int(mask.sum()))

print("Union:", so_union)
print("Majority:", so_majority)
print("Intersection:", so_intersection)

print("\nJaccard Top 1%")
print(df_top.round(6).to_string(index=False))

print("\nKiểm tra LD")
print(
    df_kiem_tra[[
        "Nhom",
        "So_ca_the",
        "So_cap_PLINK",
        "So_cap_thieu",
        "So_cap_thua",
        "Sai_lech_max"
    ]].to_string(index=False)
)

print("\nLưới LD")
print(
    df_luoi[[
        "Cua_so_kb",
        "Nguong_r2",
        "So_cap_LD",
        "So_SNP_co_lap",
        "So_thanh_phan",
        "Thanh_phan_lon_nhat",
        "Giu_GST_5",
        "Giu_In_5",
        "Giu_MI_5"
    ]].to_string(index=False)
)

print("\nSo sánh LD Superpopulation")
print(
    df_sieu_pop[[
        "Superpopulation",
        "So_ca_the",
        "So_cap_so_sanh",
        "So_cap_r2_khong_xac_dinh",
        "MAE",
        "MAE_cap_LD_cao",
        "Jaccard_0.2",
        "Jaccard_0.5",
        "Jaccard_0.8"
    ]].round(6).to_string(index=False)
)

print("\nLD của 3 SNP khảo sát")
print(df_ba_snp.round(6).to_string(index=False))
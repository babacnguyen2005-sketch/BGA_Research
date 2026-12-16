"""
Chuẩn bị toàn bộ genotype AIM sau LD pruning.

1. Tập SNP của mỗi phương pháp:

    P = {SNP_i : rank_i > 0}

    rank_i: Thứ hạng SNP sau LD pruning.

2. Tập SNP cần trích xuất:

    U = P_GST hop P_In hop P_MI

3. ALT dosage:

    X_ALT = 2 - X_REF

    X_REF: Số bản sao REF allele do PLINK xuất.
    X_ALT: Số bản sao ALT allele.

4. Minor Allele Count:

    AC = sum(X_ALT)
    MAC = min(AC, 2 * N - AC)

    N: Số cá thể Training tương ứng.

5. Kích thước ma trận:

    X.shape = (2561, |U|)

Khảo sát ban đầu:
    Union Top 1%.
    LD 500 kb, r2 = 0.5.
    GST, In, MI.

Giữ toàn bộ SNP còn lại sau pruning.
Không đặt trước kích thước panel.
Trích xuất theo từng NST để tiết kiệm RAM.
Không sử dụng genotype Test.
Không impute, scaling hoặc huấn luyện ML.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]
        / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, genome, plink, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

if len(sys.argv) != 3:
    raise SystemExit(
        "Cách chạy: "
        "python chuan_bi_genotype_aim.py <Fold> <Cap>"
    )

fold = int(sys.argv[1])
cap = sys.argv[2]

assert 1 <= fold <= 5

assert cap in [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

phuong_phap = ["GST", "In", "MI"]

aim = goc / "data/processed/aim_selection"

thu_muc = (
    goc / "data/processed/genotypes"
    / f"aim_benchmark_full/fold{fold}/{cap}"
)

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = thu_muc / "checkpoint.json"

if file_checkpoint.exists():
    raise SystemExit(
        "Checkpoint đã tồn tại."
    )


# Kiểm tra khóa AIM
file_khoa = aim / "khoa_aim_selection.json"

assert tinh_sha256(file_khoa) == (
    "332bc3c67d365be826a621e59897c93267"
    "abdde52eda803f3c803de12ee8471f"
)

khoa = doc_json(file_khoa)

assert khoa["Trang_thai"] == "DA_KHOA_KET_QUA"

hash_nguon = bam_cac_file([file_khoa])


def kiem_tra_file(file, ds_hash):

    ten = file.relative_to(goc).as_posix()

    assert ten in ds_hash, ten

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    assert hash_nguon[ten] == ds_hash[ten], ten


# Đọc mẫu
file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"
file_cv = splits / "cv_folds.csv"

for file in [
    file_train,
    file_test,
    file_cv,
    plink
]:
    kiem_tra_file(
        file,
        khoa["SHA256_nguon"]
    )

train = file_train.read_text(
    encoding="utf-8"
).splitlines()

test = file_test.read_text(
    encoding="utf-8"
).splitlines()

assert len(train) == len(set(train)) == 2561
assert len(test) == len(set(test)) == 641

assert not (set(train) & set(test))

cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique
assert set(cv["SampleID"]) == set(train)

cv = cv.set_index("SampleID").loc[train]

mask_train = (
    cv["CV_Fold"].to_numpy() != fold
)

assert mask_train.sum() == (
    khoa["Thong_ke_CV"][str(fold)]["Training"]
)

if cap not in ["5", "26"]:

    mask_train &= (
        cv["Superpopulation"].to_numpy()
        == cap
    )

N = int(mask_train.sum())

assert N > 0


# Đọc thứ hạng panel
thu_muc_panel = (
    aim / f"panel_ung_vien/fold{fold}/{cap}"
)

file_cp = thu_muc_panel / "checkpoint.json"

kiem_tra_file(
    file_cp,
    khoa["SHA256_nguon"]
)

cp = doc_json(file_cp)

assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp["Fold"] == fold
assert cp["Cap"] == cap

file_snp = (
    thu_muc_panel / "danh_sach_ung_vien.csv"
)

file_hang = (
    thu_muc_panel / "thu_hang_panel.npy"
)

file_cau_hinh = (
    thu_muc_panel / "cau_hinh_panel.csv"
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
        khoa["SHA256_nguon"]
    )

snp = pd.read_csv(
    file_snp,
    float_precision="round_trip"
)

cau_hinh = pd.read_csv(
    file_cau_hinh,
    dtype={"Cap": str}
)

mang_hang = np.load(
    file_hang,
    mmap_mode="r",
    allow_pickle=False
)

assert snp["VariantID"].is_unique

assert mang_hang.shape == (
    27, len(snp)
)

assert mang_hang.dtype == np.uint32


# Giữ toàn bộ SNP của từng phương pháp
cac_panel = []

so_snp_theo_pp = {}

for pp in phuong_phap:

    dong = cau_hinh.loc[
        (cau_hinh["Top_pct"] == 1.0)
        & (cau_hinh["Phuong_phap"] == pp)
        & (cau_hinh["Cua_so_kb"] == 500)
        & (cau_hinh["Nguong_r2"] == 0.5)
        & (cau_hinh["Chien_luoc"] == "Union")
    ]

    assert len(dong) == 1

    dong = dong.iloc[0]

    hang = mang_hang[
        int(dong["Dong_mang"])
    ]

    chi_so = np.flatnonzero(hang > 0)

    chi_so = chi_so[
        np.argsort(hang[chi_so])
    ]

    so_snp = len(chi_so)

    assert so_snp > 0
    assert so_snp == dong["So_SNP_giu"]

    assert np.array_equal(
        hang[chi_so],
        np.arange(1, so_snp + 1)
    )

    panel = snp.iloc[chi_so][[
        "NST", "POS", "VariantID",
        "MAC", f"{pp}_{cap}"
    ]].copy()

    panel = panel.rename(
        columns={f"{pp}_{cap}": "Diem"}
    )

    panel["Fold"] = fold
    panel["Cap"] = cap
    panel["Phuong_phap"] = pp

    panel["Hang"] = np.arange(
        1, so_snp + 1
    )

    assert (panel["Diem"] > 0).all()

    assert (
        np.diff(panel["Diem"].to_numpy()) <= 0
    ).all()

    cac_panel.append(panel)

    so_snp_theo_pp[pp] = so_snp

del hang
del mang_hang

df_panel = pd.concat(
    cac_panel,
    ignore_index=True
)

assert not df_panel.duplicated([
    "Phuong_phap", "VariantID"
]).any()


# Gộp SNP không trùng giữa ba phương pháp
df_snp = (
    df_panel[[
        "NST", "POS", "VariantID"
    ]]
    .drop_duplicates()
    .sort_values([
        "NST", "POS", "VariantID"
    ])
    .reset_index(drop=True)
)

assert df_snp["VariantID"].is_unique

thong_tin = df_snp[
    "VariantID"
].str.split(":", expand=True)

assert thong_tin.shape[1] == 4

assert np.array_equal(
    thong_tin[0].astype(int).to_numpy(),
    df_snp["NST"].to_numpy()
)

assert np.array_equal(
    thong_tin[1].astype(int).to_numpy(),
    df_snp["POS"].to_numpy()
)

df_snp["REF"] = thong_tin[2]
df_snp["ALT"] = thong_tin[3]

assert df_snp["REF"].isin(list("ACGT")).all()
assert df_snp["ALT"].isin(list("ACGT")).all()

assert (
    df_snp["REF"] != df_snp["ALT"]
).all()

so_snp = len(df_snp)

df_snp["Cot_genotype"] = np.arange(
    so_snp
)

anh_xa = dict(zip(
    df_snp["VariantID"],
    df_snp["Cot_genotype"]
))

df_panel["Cot_genotype"] = (
    df_panel["VariantID"].map(anh_xa)
)

assert df_panel["Cot_genotype"].notna().all()


# Danh sách mẫu trích xuất
file_keep = thu_muc / "train.keep"

file_keep.write_text(
    "#FID\tIID\n"
    + "".join(
        f"{iid}\t{iid}\n"
        for iid in train
    ),
    encoding="utf-8",
    newline="\n"
)

cac_file_dau_ra = [file_keep]

mau_index = pd.Index(train)


# Tạo ma trận genotype trên ổ đĩa
file_X = thu_muc / "genotype_aim.npy"

file_X_tam = thu_muc / "genotype_aim.npy.tmp"

X = np.lib.format.open_memmap(
    file_X_tam,
    mode="w+",
    dtype=np.uint8,
    shape=(len(train), so_snp)
)

cac_lenh = {}


# Trích xuất từng NST
for nst, nhom in df_snp.groupby(
    "NST", sort=True
):

    pfile = genome / f"chr{nst}_train_gon"

    for duoi in [
        ".pgen", ".pvar", ".psam"
    ]:

        kiem_tra_file(
            pfile.with_suffix(duoi),
            khoa["SHA256_nguon"]
        )

    file_extract = (
        thu_muc / f"chr{nst}_snp.txt"
    )

    file_extract.write_text(
        "\n".join(nhom["VariantID"]) + "\n",
        encoding="utf-8"
    )

    cac_file_dau_ra.append(file_extract)

    cot_genotype = (
        nhom["Cot_genotype"]
        .to_numpy(dtype=np.int64)
    )

    cot_raw = [
        f"{vid}_{ref}"
        for vid, ref in zip(
            nhom["VariantID"],
            nhom["REF"]
        )
    ]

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

        cac_lenh[str(nst)] = lenh

        subprocess.run(
            lenh,
            check=True,
            stdout=subprocess.DEVNULL
        )

        file_raw = prefix.with_suffix(".raw")

        da_doc = np.zeros(
            len(train),
            dtype=bool
        )

        # Đọc 128 cá thể mỗi block
        for raw in pd.read_csv(
            file_raw,
            sep=r"\s+",
            chunksize=128
        ):

            raw = raw.rename(
                columns={"#FID": "FID"}
            )

            assert raw["IID"].is_unique

            assert (
                raw["FID"] == raw["IID"]
            ).all()

            assert len(raw.columns[6:]) == (
                len(cot_raw)
            )

            assert set(raw.columns[6:]) == (
                set(cot_raw)
            )

            dong = mau_index.get_indexer(
                raw["IID"]
            )

            assert (dong >= 0).all()
            assert not da_doc[dong].any()

            dosage_ref = raw[
                cot_raw
            ].to_numpy()

            assert np.isin(
                dosage_ref, [0, 1, 2]
            ).all()

            dosage_alt = (
                2 - dosage_ref
            ).astype(np.uint8)

            X[np.ix_(
                dong,
                cot_genotype
            )] = dosage_alt

            da_doc[dong] = True

        assert da_doc.all()

        file_log = (
            thu_muc
            / f"chr{nst}_genotype.log"
        )

        shutil.copy2(
            prefix.with_suffix(".log"),
            file_log
        )

        cac_file_dau_ra.append(file_log)

    X.flush()

    print(
        f"chr{nst}: {len(nhom)} SNP",
        flush=True
    )


# Kiểm tra MAC trên đúng tập Training
so_mac_khop = 0

dong_train = np.flatnonzero(
    mask_train
)

for pp, nhom in df_panel.groupby(
    "Phuong_phap"
):

    cot = nhom[
        "Cot_genotype"
    ].to_numpy(dtype=np.int64)

    mac_cu = nhom["MAC"].to_numpy()

    # Kiểm tra 1024 SNP mỗi block
    for a in range(0, len(cot), 1024):

        b = min(
            a + 1024,
            len(cot)
        )

        gt = X[np.ix_(
            dong_train,
            cot[a:b]
        )]

        assert np.isin(
            gt, [0, 1, 2]
        ).all()

        ac = gt.sum(
            axis=0,
            dtype=np.int64
        )

        mac = np.minimum(
            ac,
            2 * N - ac
        )

        assert np.array_equal(
            mac,
            mac_cu[a:b]
        ), pp

        so_mac_khop += len(mac)

assert so_mac_khop == len(df_panel)

X.flush()

del X

file_X_tam.replace(file_X)


# Lưu danh sách SNP, mẫu và panel
file_ds_snp = (
    thu_muc / "danh_sach_snp.csv"
)

file_ds_mau = (
    thu_muc / "danh_sach_mau.csv"
)

file_panel = (
    thu_muc / "ke_hoach_panel.csv"
)

df_snp.to_csv(
    file_ds_snp,
    index=False
)

pd.DataFrame({
    "SampleID": train
}).to_csv(
    file_ds_mau,
    index=False
)

df_panel.to_csv(
    file_panel,
    index=False
)

cac_file_dau_ra.extend([
    file_X,
    file_ds_snp,
    file_ds_mau,
    file_panel
])


# Kiểm tra ma trận đã lưu
X = np.load(
    file_X,
    mmap_mode="r",
    allow_pickle=False
)

assert X.shape == (
    2561, so_snp
)

assert X.dtype == np.uint8

for a in range(0, so_snp, 1024):

    b = min(a + 1024, so_snp)

    assert np.isin(
        X[:, a:b], [0, 1, 2]
    ).all()

del X


# Checkpoint
ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "Fold": fold,
        "Cap": cap,
        "So_ca_the": 2561,
        "So_ca_the_tinh_MAC": N,
        "So_SNP_khong_trung": so_snp,
        "So_SNP_theo_phuong_phap": so_snp_theo_pp,
        "Top_pct": 1.0,
        "Cua_so_kb": 500,
        "Nguong_r2": 0.5,
        "Chien_luoc": "Union",
        "Giu_toan_bo_SNP_sau_pruning": True,
        "Co_dinh_kich_thuoc_panel": False,
        "So_kiem_tra_MAC_khop": so_mac_khop,
        "Ma_hoa": "ALT dosage",
        "Kieu_du_lieu": "uint8",
        "So_missing": 0,
        "Da_impute": False,
        "Da_scaling": False,
        "Trich_xuat_test": False,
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

print(f"\nFold {fold} - Cap {cap}")

for pp, n in so_snp_theo_pp.items():
    print(f"{pp}: {n} SNP")

print("Số SNP không trùng:", so_snp)

print("Kích thước genotype:", (2561, so_snp))

print("Số lượt MAC khớp:", so_mac_khop)

print("Số missing:", 0)

print(
    "Dung lượng MiB:",
    round(file_X.stat().st_size / 1024**2, 2)
)
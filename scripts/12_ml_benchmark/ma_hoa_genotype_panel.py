"""
Mã hóa genotype của các panel tham chiếu.

1. ALT dosage:

    X_ij = a_ij1 + a_ij2

Trong đó:
    i: Cá thể.
    j: SNP.
    a_ij1, a_ij2: Hai allele thuộc {0, 1}.
    X_ij: Số bản sao ALT allele, thuộc {0, 1, 2}.

2. Xử lý allele ngoài panel:

    X_ij = NaN nếu:
        GT chính bị thiếu, hoặc
        GT ngoài panel bị thiếu, hoặc
        Dosage ngoài panel > 0.

3. Missing rate:

    Missing_rate = N_missing / N_total * 100

4. Kích thước ma trận:

    Gabara5   = 2561 * 5
    Kidd55    = 2561 * 55
    Seldin128 = 2561 * 128

    Ma trận kết hợp = 2561 * 170 = 435370 ô.

Giữ nguyên thứ tự SNP của từng panel theo manifest.
Không áp dụng MAC và LD pruning cho panel tham chiếu.
Không impute, scaling hoặc huấn luyện ML.
Không sử dụng genotype Test.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]
        / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

thu_muc = goc / "data/processed/genotypes"

file_cp_gt = (
    thu_muc / "checkpoint_gt_panel_train.json"
)

file_checkpoint = (
    thu_muc / "checkpoint_dosage_panel_train.json"
)

if file_checkpoint.exists():
    raise SystemExit(
        "Checkpoint mã hóa đã tồn tại."
    )

cp = doc_json(file_cp_gt)

assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp["So_ca_the"] == 2561
assert cp["So_SNP_panel"] == 170
assert cp["So_record_VCF"] == 172
assert cp["So_o_genotype"] == 440492
assert cp["So_o_GT_bat_thuong"] == 0
assert cp["Giu_GT_goc"] is True
assert cp["Trich_xuat_test"] is False


# Kiểm tra file nguồn
file_gt = (
    thu_muc / "gt_panel_train_172_record.csv"
)

file_bao_cao_gt = (
    thu_muc / "bao_cao_gt_panel_train.csv"
)

file_manifest = (
    goc / "data/processed/panels"
    / "manifest_ket_hop170_chinh_thuc.csv"
)

file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"
file_cv = splits / "cv_folds.csv"


def kiem_tra_hash(file, ds):

    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten
    assert tinh_sha256(file) == ds[ten], ten


for file in [file_gt, file_bao_cao_gt]:

    kiem_tra_hash(
        file,
        cp["SHA256_dau_ra"]
    )

for file in [
    file_manifest,
    file_train,
    file_test,
    file_cv
]:

    kiem_tra_hash(
        file,
        cp["SHA256_nguon"]
    )


# Đọc danh sách mẫu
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


# Đọc genotype và manifest
gt = pd.read_csv(
    file_gt,
    dtype=str,
    keep_default_na=False
)

manifest = pd.read_csv(
    file_manifest,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

assert gt.shape == (2561, 173)

assert gt["SampleID"].tolist() == train

assert len(manifest) == 170
assert manifest["rsid"].is_unique

assert (
    manifest["GenomeBuild"] == "GRCh38"
).all()

assert manifest["VCF_ID"].is_unique


# Kiểm tra danh sách record
ds_record = []

for dong in manifest.to_dict("records"):

    ds_record.append(
        dong["VCF_ID"]
    )

    so_record = int(
        dong["So_record_VCF"]
    )

    assert so_record in [1, 2]

    if so_record == 2:

        ds_record.append(
            dong["VCF_ID_ngoai_panel"]
        )

assert len(ds_record) == 172
assert len(set(ds_record)) == 172

assert gt.columns.tolist() == (
    ["SampleID"] + ds_record
)


# Chuyển GT thành ALT dosage
def ma_hoa_gt(cot_gt):

    assert cot_gt.str.fullmatch(
        r"[01.][|/][01.]"
    ).all()

    allele_1 = cot_gt.str[0]
    allele_2 = cot_gt.str[2]

    a1 = allele_1.map({
        "0": 0,
        "1": 1,
        ".": np.nan
    }).to_numpy(dtype=np.float64)

    a2 = allele_2.map({
        "0": 0,
        "1": 1,
        ".": np.nan
    }).to_numpy(dtype=np.float64)

    dosage = a1 + a2

    hop_le = (
        np.isnan(dosage)
        | np.isin(dosage, [0, 1, 2])
    )

    assert hop_le.all()

    return dosage


# Mã hóa 170 SNP
du_lieu = {
    "SampleID": train
}

bao_cao = []

bao_cao_ngoai_panel = []

for dong in manifest.to_dict("records"):

    rsid = dong["rsid"]

    vid = dong["VCF_ID"]

    dosage = ma_hoa_gt(
        gt[vid]
    )

    thieu_goc = np.isnan(dosage)

    mang_allele_ngoai = np.zeros(
        len(train),
        dtype=bool
    )

    thieu_gt_ngoai = np.zeros(
        len(train),
        dtype=bool
    )

    if int(dong["So_record_VCF"]) == 2:

        vid_ngoai = dong[
            "VCF_ID_ngoai_panel"
        ]

        dosage_ngoai = ma_hoa_gt(
            gt[vid_ngoai]
        )

        mang_allele_ngoai = (
            dosage_ngoai > 0
        )

        thieu_gt_ngoai = np.isnan(
            dosage_ngoai
        )

        # Hai record cùng locus không được
        # có tổng ALT dosage vượt quá 2
        day_du = (
            ~thieu_goc
            & ~thieu_gt_ngoai
        )

        assert (
            dosage[day_du]
            + dosage_ngoai[day_du]
            <= 2
        ).all(), rsid

        thieu_bo_sung = (
            ~thieu_goc
            & (
                mang_allele_ngoai
                | thieu_gt_ngoai
            )
        )

        # Quy tắc missing bảo thủ
        dosage[
            mang_allele_ngoai
            | thieu_gt_ngoai
        ] = np.nan

        bao_cao_ngoai_panel.append({
            "rsid": rsid,
            "VCF_ID_ngoai_panel": vid_ngoai,
            "So_ca_the_mang_allele_ngoai": int(
                mang_allele_ngoai.sum()
            ),
            "So_GT_ngoai_thieu": int(
                thieu_gt_ngoai.sum()
            ),
            "So_missing_bo_sung": int(
                thieu_bo_sung.sum()
            )
        })

    so_0 = int((dosage == 0).sum())
    so_1 = int((dosage == 1).sum())
    so_2 = int((dosage == 2).sum())

    so_thieu = int(
        np.isnan(dosage).sum()
    )

    assert (
        so_0 + so_1 + so_2 + so_thieu
        == len(train)
    )

    du_lieu[rsid] = pd.array(
        dosage,
        dtype="Int8"
    )

    bao_cao.append({
        "rsid": rsid,
        "REF": dong["REF"],
        "ALT": dong["ALT"],
        "So_GT_0": so_0,
        "So_GT_1": so_1,
        "So_GT_2": so_2,
        "Missing_goc": int(
            thieu_goc.sum()
        ),
        "Missing_bo_sung": (
            so_thieu - int(thieu_goc.sum())
        ),
        "Missing_tong": so_thieu,
        "Missing_pct": (
            100 * so_thieu / len(train)
        )
    })


# Ma trận kết hợp
df = pd.DataFrame(du_lieu)

assert df.shape == (2561, 171)

assert df["SampleID"].tolist() == train

df_bao_cao = pd.DataFrame(bao_cao)

df_ngoai_panel = pd.DataFrame(
    bao_cao_ngoai_panel
)

assert set(df_ngoai_panel["rsid"]) == {
    "rs10954737",
    "rs1503767"
}

tong_thieu = int(
    df.iloc[:, 1:].isna().sum().sum()
)

assert tong_thieu == (
    df_bao_cao["Missing_tong"].sum()
)

assert (
    df_bao_cao["Missing_bo_sung"].sum()
    == df_ngoai_panel["So_missing_bo_sung"].sum()
)


# Lấy đúng thứ tự SNP của từng panel
cac_panel = {
    "Gabara5": 5,
    "Kidd55": 55,
    "Seldin128": 128
}

ds_snp_panel = {}

for panel, so_snp in cac_panel.items():

    cot_stt = f"STT_{panel}"

    stt = pd.to_numeric(
        manifest[cot_stt],
        errors="coerce"
    )

    mask = stt.notna() & (stt > 0)

    bang = manifest.loc[
        mask,
        ["rsid"]
    ].copy()

    bang["STT"] = stt[mask]

    bang = bang.sort_values("STT")

    assert len(bang) == so_snp, panel

    assert bang["STT"].tolist() == (
        list(range(1, so_snp + 1))
    )

    ds_snp_panel[panel] = (
        bang["rsid"].tolist()
    )


# Kiểm tra quan hệ giữa các panel
gabara = set(ds_snp_panel["Gabara5"])
kidd = set(ds_snp_panel["Kidd55"])
seldin = set(ds_snp_panel["Seldin128"])

assert gabara <= kidd

assert len(kidd & seldin) == 13

assert len(gabara | kidd | seldin) == 170

assert (
    gabara | kidd | seldin
) == set(manifest["rsid"])


# Lưu dữ liệu
cac_file_dau_ra = []


def luu_csv(bang, ten):

    file = thu_muc / ten

    file_tam = file.with_name(
        file.name + ".tmp"
    )

    bang.to_csv(
        file_tam,
        index=False,
        na_rep=""
    )

    file_tam.replace(file)

    cac_file_dau_ra.append(file)

    return file


luu_csv(
    df,
    "dosage_panel_train_170_snp.csv"
)

luu_csv(
    df_bao_cao,
    "bao_cao_dosage_panel.csv"
)

luu_csv(
    df_ngoai_panel,
    "bao_cao_allele_ngoai_panel.csv"
)


# Tách ba panel tham chiếu
thong_ke_panel = []

for panel, ds_snp in ds_snp_panel.items():

    df_panel = df[
        ["SampleID"] + ds_snp
    ].copy()

    assert df_panel.shape == (
        2561,
        len(ds_snp) + 1
    )

    so_thieu = int(
        df_panel[ds_snp].isna().sum().sum()
    )

    so_o = 2561 * len(ds_snp)

    file = luu_csv(
        df_panel,
        f"dosage_train_{panel}.csv"
    )

    # Đọc lại để kiểm tra
    doc_lai = pd.read_csv(
        file,
        dtype={
            "SampleID": str,
            **{
                snp: "Int8"
                for snp in ds_snp
            }
        }
    )

    assert doc_lai.equals(df_panel)

    thong_ke_panel.append({
        "Panel": panel,
        "So_ca_the": 2561,
        "So_SNP": len(ds_snp),
        "So_o_genotype": so_o,
        "Missing": so_thieu,
        "Missing_pct": (
            100 * so_thieu / so_o
        )
    })

df_thong_ke = pd.DataFrame(
    thong_ke_panel
)

luu_csv(
    df_thong_ke,
    "tong_hop_dosage_panel.csv"
)


# Checkpoint
ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "GenomeBuild": "GRCh38",
        "So_ca_the": 2561,
        "So_SNP": 170,
        "So_o_genotype": 435370,
        "So_o_missing": tong_thieu,
        "So_o_missing_goc": int(
            df_bao_cao["Missing_goc"].sum()
        ),
        "So_o_missing_bo_sung": int(
            df_bao_cao["Missing_bo_sung"].sum()
        ),
        "Ma_hoa": "ALT dosage",
        "Gia_tri_hop_le": [0, 1, 2],
        "Allele_ngoai_panel": "Missing",
        "Danh_sach_SNP_panel": ds_snp_panel,
        "Thong_ke_panel": thong_ke_panel,
        "Da_impute": False,
        "Da_scaling": False,
        "Trich_xuat_test": False,
        "SHA256_nguon": bam_cac_file([
            file_cp_gt,
            file_gt,
            file_bao_cao_gt,
            file_manifest,
            file_train,
            file_test,
            file_cv
        ]),
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("Số cá thể:", len(df))
print("Số SNP:", len(df.columns) - 1)
print("Số ô missing:", tong_thieu)

print("\nAllele ngoài panel:")

print(
    df_ngoai_panel.to_string(index=False)
)

print("\nPanel tham chiếu:")

print(
    df_thong_ke.round(6).to_string(index=False)
)
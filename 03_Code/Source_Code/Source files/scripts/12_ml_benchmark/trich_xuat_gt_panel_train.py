"""
Trích xuất genotype gốc của các panel tham chiếu.

1. Số SNP tham chiếu không trùng lặp:

    N_SNP = 170

2. Số record cần trích xuất:

    N_record = N_SNP + N_extra
             = 170 + 2
             = 172

3. Số ô genotype:

    N_GT = N_train * N_record
         = 2561 * 172
         = 440492

4. Định danh record VCF:

    Key = (CHROM, POS, ID, REF, ALT)

5. Kiểm tra genotype:

    GT = a1 / a2 hoặc a1 | a2

    a1, a2 thuộc {0, 1, .}

Trong đó:
    0: Reference allele.
    1: Alternative allele.
    .: Allele bị thiếu.
    |: Phased genotype.
    /: Unphased genotype.

Trích xuất đúng 172 record theo manifest GRCh38.
Giữ nguyên genotype dạng chuỗi.
Chưa chuyển genotype thành dosage 0, 1, 2.
Chưa xử lý allele ngoài panel.
Chưa impute missing genotype.

Chỉ trích xuất 2561 cá thể Training.
Không trích xuất genotype Test.
"""

from pathlib import Path
from collections import defaultdict
import subprocess
import re
import sys

import pandas as pd

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "10_qc_genome"
    )
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

bcftools = Path(
    r"C:\msys64\ucrt64\bin\bcftools.exe"
)

thu_muc_raw = goc / "data/raw"

thu_muc_panel = (
    goc / "data/processed/panels"
)

thu_muc = (
    goc / "data/processed/genotypes"
)

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = (
    thu_muc / "checkpoint_gt_panel_train.json"
)

if file_checkpoint.exists():

    raise SystemExit(
        "Checkpoint đã tồn tại."
    )

assert bcftools.is_file()


# Kiểm tra file khóa AIM
file_khoa_aim = (
    goc
    / "data/processed/aim_selection"
    / "khoa_aim_selection.json"
)

assert tinh_sha256(file_khoa_aim) == (
    "332bc3c67d365be826a621e59897c93267"
    "abdde52eda803f3c803de12ee8471f"
)

khoa_aim = doc_json(file_khoa_aim)

assert khoa_aim["Trang_thai"] == "DA_KHOA_KET_QUA"
assert khoa_aim["So_ca_the_train"] == 2561
assert khoa_aim["So_ca_the_test"] == 641


# Kiểm tra tập mẫu
file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"
file_cv = splits / "cv_folds.csv"

file_khoa_qc = (
    splits / "khoa_thiet_ke_thuc_nghiem.json"
)

for file in [
    file_train,
    file_test,
    file_cv,
    file_khoa_qc
]:

    ten = file.relative_to(goc).as_posix()

    assert tinh_sha256(file) == (
        khoa_aim["SHA256_nguon"][ten]
    ), ten

train = file_train.read_text(
    encoding="utf-8"
).splitlines()

test = file_test.read_text(
    encoding="utf-8"
).splitlines()

tap_train = set(train)
tap_test = set(test)

assert len(train) == len(tap_train) == 2561
assert len(test) == len(tap_test) == 641

assert not (tap_train & tap_test)

cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique

assert set(cv["SampleID"]) == tap_train


# Đọc manifest panel
file_manifest = (
    thu_muc_panel
    / "manifest_ket_hop170_chinh_thuc.csv"
)

manifest = pd.read_csv(
    file_manifest,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

assert len(manifest) == 170

assert manifest["rsid"].is_unique

assert (
    manifest["GenomeBuild"] == "GRCh38"
).all()

khoa_qc = doc_json(file_khoa_qc)

ten_manifest = file_manifest.relative_to(
    goc
).as_posix()

hash_manifest = tinh_sha256(file_manifest)

# Đối chiếu mã băm manifest nếu đã được khóa
hash_manifest_cu = khoa_qc[
    "SHA256_file_dau_vao"
].get(ten_manifest)

if hash_manifest_cu is not None:

    assert hash_manifest == hash_manifest_cu

else:

    print(
        "Manifest chưa có hash trong khóa cũ; "
        "ghi nhận hash hiện tại."
    )


def chuan_hoa_nst(chrom):

    nst = int(
        str(chrom).removeprefix("chr")
    )

    assert 1 <= nst <= 22

    return f"chr{nst}"


# Xây dựng định danh 172 record
cac_record = {}

theo_nst = defaultdict(set)

thu_tu_record = []


def them_record(
    rsid, chrom, pos, vid,
    ref, alt, vai_tro
):

    assert ref in {"A", "C", "G", "T"}
    assert alt in {"A", "C", "G", "T"}

    assert ref != alt
    assert vid not in {"", "."}

    khoa = (
        chrom, pos, vid, ref, alt
    )

    assert khoa not in cac_record, khoa

    cac_record[khoa] = {
        "rsid": rsid,
        "VCF_ID": vid,
        "Vai_tro": vai_tro
    }

    theo_nst[chrom].add(pos)

    thu_tu_record.append(vid)


for dong in manifest.to_dict("records"):

    rsid = dong["rsid"]

    chrom = chuan_hoa_nst(
        dong["CHROM"]
    )

    pos = int(dong["POS"])

    ref = dong["REF"]
    alt = dong["ALT"]

    vid = dong["VCF_ID"]

    them_record(
        rsid,
        chrom,
        pos,
        vid,
        ref,
        alt,
        "Chinh"
    )

    so_record = int(
        dong["So_record_VCF"]
    )

    assert so_record in {1, 2}

    if so_record == 2:

        them_record(
            rsid,
            chrom,
            pos,
            dong["VCF_ID_ngoai_panel"],
            ref,
            dong["ALT_ngoai_panel"],
            "Ngoai_panel"
        )


assert len(cac_record) == 172

assert len(set(thu_tu_record)) == 172

cac_ngoai_panel = {
    tt["rsid"]
    for tt in cac_record.values()
    if tt["Vai_tro"] == "Ngoai_panel"
}

assert cac_ngoai_panel == {
    "rs10954737",
    "rs1503767"
}


# Trích xuất GT theo từng NST
gt_theo_record = {}

bao_cao = []

cac_lenh = {}

cac_file_vcf = []

mau_gt = re.compile(
    r"^[01.][|/][01.]$"
)

for chrom in sorted(
    theo_nst,
    key=lambda x: int(x[3:])
):

    vcf = thu_muc_raw / (
        f"1kGP_high_coverage_Illumina.{chrom}."
        "filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )

    file_index = Path(
        str(vcf) + ".tbi"
    )

    assert vcf.is_file()
    assert file_index.is_file()

    cac_file_vcf.extend([
        vcf,
        file_index
    ])

    vi_tri = sorted(
        theo_nst[chrom]
    )

    vung = ",".join(
        f"{chrom}:{pos}-{pos}"
        for pos in vi_tri
    )

    lenh = [
        str(bcftools),
        "query",
        "-S", str(file_train),
        "-r", vung,
        "--regions-overlap", "0",
        "-f",
        r"%CHROM\t%POS\t%ID\t%REF\t%ALT"
        r"[\t%SAMPLE=%GT]\n",
        str(vcf)
    ]

    cac_lenh[chrom] = lenh

    ket_qua = subprocess.run(
        lenh,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True
    )

    for dong in ket_qua.stdout.splitlines():

        cac_cot = dong.split("\t")

        chrom_gt, pos, vid, ref, alt = (
            cac_cot[:5]
        )

        khoa = (
            chuan_hoa_nst(chrom_gt),
            int(pos),
            vid,
            ref,
            alt
        )

        # Không dùng record ngoài manifest
        if khoa not in cac_record:
            continue

        assert vid not in gt_theo_record

        gt_mau = {}

        for cot in cac_cot[5:]:

            iid, gt = cot.split(
                "=",
                maxsplit=1
            )

            assert iid not in gt_mau

            gt_mau[iid] = gt

        assert len(gt_mau) == 2561

        assert set(gt_mau) == tap_train

        assert not (
            set(gt_mau) & tap_test
        )

        # Sắp xếp mẫu đúng theo train_samples.txt
        ds_gt = [
            gt_mau[iid]
            for iid in train
        ]

        day_du = 0
        thieu_toan_bo = 0
        thieu_mot_allele = 0
        bat_thuong = 0

        for gt in ds_gt:

            if not mau_gt.fullmatch(gt):

                bat_thuong += 1

                continue

            so_thieu = gt.count(".")

            if so_thieu == 0:

                day_du += 1

            elif so_thieu == 1:

                thieu_mot_allele += 1

            else:

                thieu_toan_bo += 1

        assert (
            day_du
            + thieu_toan_bo
            + thieu_mot_allele
            + bat_thuong
            == 2561
        )

        assert bat_thuong == 0, vid

        gt_theo_record[vid] = ds_gt

        tt = cac_record[khoa]

        bao_cao.append({
            "rsid": tt["rsid"],
            "VCF_ID": vid,
            "Vai_tro": tt["Vai_tro"],
            "So_ca_the": len(ds_gt),
            "GT_day_du": day_du,
            "GT_thieu_toan_bo": thieu_toan_bo,
            "GT_thieu_mot_allele": thieu_mot_allele,
            "GT_bat_thuong": bat_thuong
        })


# Kiểm tra đủ record
assert set(gt_theo_record) == (
    set(thu_tu_record)
)

assert len(gt_theo_record) == 172

assert len(bao_cao) == 172


# Tạo ma trận genotype
du_lieu = {
    "SampleID": train
}

for vid in thu_tu_record:

    du_lieu[vid] = gt_theo_record[vid]

df_gt = pd.DataFrame(du_lieu)

assert df_gt.shape == (2561, 173)

assert df_gt["SampleID"].is_unique

assert df_gt["SampleID"].tolist() == train

assert not df_gt.isna().any().any()

df_bao_cao = pd.DataFrame(bao_cao)

df_bao_cao = (
    df_bao_cao
    .set_index("VCF_ID")
    .loc[thu_tu_record]
    .reset_index()
)

tong_gt = int(
    df_bao_cao["So_ca_the"].sum()
)

assert tong_gt == 440492

tong_thieu = int(
    df_bao_cao[
        "GT_thieu_toan_bo"
    ].sum()
    + df_bao_cao[
        "GT_thieu_mot_allele"
    ].sum()
)


# Lưu kết quả
file_gt = (
    thu_muc
    / "gt_panel_train_172_record.csv"
)

file_bao_cao = (
    thu_muc
    / "bao_cao_gt_panel_train.csv"
)


def luu_csv(df, file):

    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(
        file_tam,
        index=False
    )

    file_tam.replace(file)


luu_csv(df_gt, file_gt)

luu_csv(
    df_bao_cao,
    file_bao_cao
)


# Kiểm tra dữ liệu sau khi lưu
doc_lai = pd.read_csv(
    file_gt,
    dtype=str,
    keep_default_na=False
)

assert doc_lai.equals(df_gt)


# Checkpoint
hash_nguon = bam_cac_file([
    file_khoa_aim,
    file_khoa_qc,
    file_manifest,
    file_train,
    file_test,
    file_cv
])

# bcftools nằm ngoài thư mục dự án
hash_bcftools = tinh_sha256(bcftools)

# Ghi nhận hash VCF và index nguồn
hash_nguon.update(
    bam_cac_file(cac_file_vcf)
)

ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "GenomeBuild": "GRCh38",
        "So_ca_the": 2561,
        "So_SNP_panel": 170,
        "So_record_VCF": 172,
        "So_record_ngoai_panel": 2,
        "So_o_genotype": tong_gt,
        "So_o_GT_thieu": tong_thieu,
        "So_o_GT_bat_thuong": 0,
        "Giu_GT_goc": True,
        "Da_ma_hoa_dosage": False,
        "Da_xu_ly_allele_ngoai_panel": False,
        "Da_impute_missing": False,
        "Trich_xuat_test": False,
        "Manifest_khop_hash_cu": (
            hash_manifest_cu is not None
        ),
        "Lenh_bcftools": cac_lenh,
        "SHA256_bcftools": hash_bcftools,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_gt,
            file_bao_cao
        ])
    }
)

print("Số cá thể:", len(df_gt))

print("Số record VCF:", len(gt_theo_record))

print("Tổng ô genotype:", tong_gt)

print("Số ô GT thiếu:", tong_thieu)

print("Số ô GT bất thường:", 0)

print(
    "\nRecord ngoài panel:\n",
    df_bao_cao.loc[
        df_bao_cao["Vai_tro"] == "Ngoai_panel"
    ].to_string(index=False)
)
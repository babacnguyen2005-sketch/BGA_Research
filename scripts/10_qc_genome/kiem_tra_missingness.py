from pathlib import Path
from collections import Counter
import subprocess
import hashlib
import statistics
import csv
import json

goc = Path(__file__).resolve().parents[2]
genome = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"
dau_ra = goc / "data/processed/qc_genome/missingness"

plink = goc / "tools/plink2/plink2.exe"

nst = 22
fold = 1

dau_ra.mkdir(parents=True, exist_ok=True)

def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

khoa = json.loads(
    (splits / "khoa_thiet_ke_thuc_nghiem.json").read_text(
        encoding="utf-8"
    )
)

qc = khoa["QC_cau_truc"]
assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["Nhom_loai"] == ["C"]

file_loai = goc / (
    "data/processed/qc_genome/cau_truc/snp_loai_cau_truc.txt"
)

assert tinh_sha256(file_loai) == qc["SHA256_file"][
    file_loai.relative_to(goc).as_posix()
]

# Kiểm tra thiết kế CV
file_cv = splits / "cv_folds.csv"

assert tinh_sha256(file_cv) == khoa["SHA256_file_dau_vao"][
    file_cv.relative_to(goc).as_posix()
]

with file_cv.open(encoding="utf-8-sig", newline="") as f:
    cv = list(csv.DictReader(f))

train = {
    r["SampleID"] for r in cv
    if int(r["CV_Fold"]) != fold
}

validation = {
    r["SampleID"] for r in cv
    if int(r["CV_Fold"]) == fold
}

test = set(
    (splits / "test_samples.txt").read_text().splitlines()
)

assert len(train) == 2049
assert len(validation) == 512
assert len(test) == 641
assert not train & validation
assert not train & test

# Tạo danh sách FID và IID cho PLINK
file_keep = dau_ra / f"fold{fold}_train.keep"

with file_keep.open("w", encoding="utf-8") as f:
    f.write("#FID\tIID\n")
    for mau in sorted(train):
        f.write(f"{mau}\t{mau}\n")

prefix = genome / f"chr{nst}_train_gon"
out = dau_ra / f"chr{nst}_fold{fold}"

checkpoint = json.loads(
    (genome / f"bao_cao/chr{nst}.json").read_text(
        encoding="utf-8"
    )
)

for duoi in [".pgen", ".pvar", ".psam"]:
    file = prefix.with_suffix(duoi)
    assert tinh_sha256(file) == checkpoint["SHA256"][file.name]

subprocess.run([
    str(plink),
    "--pfile", str(prefix),
    "--keep", str(file_keep),
    "--exclude", str(file_loai),
    "--missing",
    "scols=nmiss,nobs,fmiss",
    "vcols=nmiss,nobs,fmiss",
    "--threads", "4",
    "--memory", "2048",
    "--out", str(out)
], check=True)

def doc_bao_cao(file):
    with file.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()
        for dong in f:
            yield dict(zip(cot, dong.split()))

nguong = [0, 0.1, 0.5, 1, 2, 5]
dem_mau = Counter()
dem_snp = Counter()

missing_mau = []
mau_da_gap = set()
tong_missing_mau = 0

# Missingness theo cá thể
for r in doc_bao_cao(out.with_suffix(".smiss")):
    mau = r["IID"]
    thieu = int(r["MISSING_CT"])
    tong = int(r["OBS_CT"])

    assert mau not in mau_da_gap
    mau_da_gap.add(mau)

    assert tong == 902666
    assert 0 <= thieu <= tong

    ty_le = 100 * thieu / tong
    missing_mau.append(ty_le)
    tong_missing_mau += thieu

    for n in nguong:
        dem_mau[n] += int(ty_le > n)

assert mau_da_gap == train

# Missingness theo SNP
so_snp = 0
tong_missing_snp = 0
missing_snp_max = 0
phan_bo = Counter()

for r in doc_bao_cao(out.with_suffix(".vmiss")):
    thieu = int(r["MISSING_CT"])
    tong = int(r["OBS_CT"])

    assert tong == len(train)
    assert 0 <= thieu <= tong

    ty_le = 100 * thieu / tong

    so_snp += 1
    tong_missing_snp += thieu
    missing_snp_max = max(missing_snp_max, ty_le)
    phan_bo[thieu] += 1

    for n in nguong:
        dem_snp[n] += int(ty_le > n)

assert so_snp == 902666
assert tong_missing_mau == tong_missing_snp

tong_genotype = len(train) * so_snp

print("\nSố cá thể:", len(train))
print("Số SNP:", so_snp)
print("Tổng genotype:", tong_genotype)
print("Genotype missing:", tong_missing_snp)
print("Missing rate chung (%):",
      100 * tong_missing_snp / tong_genotype)

print("\nSample missing rate (%)")
print("Min:", min(missing_mau))
print("Mean:", statistics.mean(missing_mau))
print("Median:", statistics.median(missing_mau))
print("Max:", max(missing_mau))

print("\nVariant missing rate (%)")
print("Max:", missing_snp_max)
print("SNP không missing:", phan_bo[0])
print("SNP missing hoàn toàn:", phan_bo[len(train)])

print("\nNgưỡng (%)\tCá thể vượt ngưỡng\tSNP vượt ngưỡng")

for n in nguong:
    print(n, dem_mau[n], dem_snp[n], sep="\t")
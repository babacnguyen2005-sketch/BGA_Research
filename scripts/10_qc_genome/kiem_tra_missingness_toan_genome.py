from pathlib import Path
from collections import Counter
import subprocess
import hashlib
import statistics
import json
import csv

goc = Path(__file__).resolve().parents[2]
genome = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"
cau_truc = goc / "data/processed/qc_genome/cau_truc"
dau_ra = goc / "data/processed/qc_genome/missingness/toan_train"
plink = goc / "tools/plink2/plink2.exe"

dau_ra.mkdir(parents=True, exist_ok=True)

def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def doc_json(file):
    return json.loads(file.read_text(encoding="utf-8"))

khoa = doc_json(splits / "khoa_thiet_ke_thuc_nghiem.json")
qc = khoa["QC_cau_truc"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["Nhom_loai"] == ["C"]

file_loai = cau_truc / "snp_loai_cau_truc.txt"

assert tinh_sha256(file_loai) == qc["SHA256_file"][
    file_loai.relative_to(goc).as_posix()
]

cau_hinh = doc_json(splits / "cau_hinh_split.json")

for ten in ["train_samples.txt", "test_samples.txt"]:
    assert tinh_sha256(splits / ten) == (
        cau_hinh["SHA256_file_dau_ra"][ten]
    )

train = set((splits / "train_samples.txt").read_text().splitlines())
test = set((splits / "test_samples.txt").read_text().splitlines())

assert len(train) == 2561
assert len(test) == 641
assert not train & test

missing_mau = Counter({mau: 0 for mau in train})
tong_snp = 0
bao_cao = []

for nst in range(1, 23):
    prefix = genome / f"chr{nst}_train_gon"
    out = dau_ra / f"chr{nst}_train"

    checkpoint = doc_json(
        genome / f"bao_cao/chr{nst}.json"
    )

    for duoi in [".pgen", ".pvar", ".psam"]:
        file = prefix.with_suffix(duoi)
        assert tinh_sha256(file) == checkpoint["SHA256"][file.name]

    file_kiem_ke = cau_truc / f"chr{nst}_kiem_ke.json"

    assert tinh_sha256(file_kiem_ke) == qc["SHA256_bao_cao_NST"][
        file_kiem_ke.relative_to(goc).as_posix()
    ]

    kiem_ke = doc_json(file_kiem_ke)
    so_snp = (
        kiem_ke["Tong_SNP_PVAR"]
        - kiem_ke["So_SNP_theo_nhan"]["C"]
    )

    subprocess.run([
        str(plink),
        "--pfile", str(prefix),
        "--exclude", str(file_loai),
        "--missing", "sample-only",
        "scols=nmiss,nobs,fmiss",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(out)
    ], check=True)

    da_gap = set()
    missing_nst = 0

    with out.with_suffix(".smiss").open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        for dong in f:
            r = dict(zip(cot, dong.split()))

            mau = r["IID"]
            thieu = int(r["MISSING_CT"])
            tong = int(r["OBS_CT"])

            assert mau in train
            assert mau not in da_gap
            assert tong == so_snp
            assert 0 <= thieu <= tong

            da_gap.add(mau)
            missing_mau[mau] += thieu
            missing_nst += thieu

    assert da_gap == train

    tong_snp += so_snp

    bao_cao.append({
        "NST": nst,
        "So_ca_the": len(train),
        "So_SNP": so_snp,
        "So_genotype": len(train) * so_snp,
        "So_missing": missing_nst,
        "Missing_rate_pct": (
            100 * missing_nst / (len(train) * so_snp)
        )
    })

assert tong_snp == qc["So_SNP_giu"] == 60349444

tong_missing = sum(missing_mau.values())
tong_genotype = len(train) * tong_snp

assert tong_missing == sum(d["So_missing"] for d in bao_cao)

with (dau_ra / "missingness_theo_nst.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(bao_cao[0]))
    writer.writeheader()
    writer.writerows(bao_cao)

with (dau_ra / "missingness_theo_ca_the.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "SampleID", "So_SNP", "So_missing", "Missing_rate_pct"
    ])

    for mau in sorted(train):
        writer.writerow([
            mau,
            tong_snp,
            missing_mau[mau],
            100 * missing_mau[mau] / tong_snp
        ])

ty_le_mau = [
    100 * n / tong_snp for n in missing_mau.values()
]

print("\nNST\tSo SNP\tMissing")

for d in bao_cao:
    print(d["NST"], d["So_SNP"], d["So_missing"], sep="\t")

print("\nSố NST:", len(bao_cao))
print("Số cá thể:", len(train))
print("Tổng SNP:", tong_snp)
print("Tổng genotype:", tong_genotype)
print("Tổng missing:", tong_missing)
print("Missing rate chung (%):",
      100 * tong_missing / tong_genotype)

print("Cá thể có missing:",
      sum(n > 0 for n in missing_mau.values()))

print("\nSample missing rate (%)")
print("Min:", min(ty_le_mau))
print("Mean:", statistics.mean(ty_le_mau))
print("Median:", statistics.median(ty_le_mau))
print("Max:", max(ty_le_mau))
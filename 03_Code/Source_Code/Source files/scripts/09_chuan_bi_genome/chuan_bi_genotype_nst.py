
from pathlib import Path
from itertools import zip_longest
from time import perf_counter
import subprocess
import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
import hashlib
import json

def tim_thu_muc_goc():
    for p in Path(__file__).resolve().parents:
        if all((p / ten).is_dir() for ten in
               ["data", "configs", "scripts", "metadata"]):
            return p
    raise FileNotFoundError("Không tìm thấy thư mục gốc")

goc = tim_thu_muc_goc()
nst = int(sys.argv[1])
assert 1 <= nst <= 22

bcftools = r"C:\msys64\ucrt64\bin\bcftools.exe"
plink = str(goc / "tools/plink2/plink2.exe")
thu_muc = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"

file_train = splits / "train_samples.txt"
file_test = splits / "test_samples.txt"

cau_hinh = json.loads(
    (splits / "cau_hinh_split.json").read_text(encoding="utf-8")
)

for file in [file_train, file_test]:
    assert hashlib.sha256(file.read_bytes()).hexdigest() == (
        cau_hinh["SHA256_file_dau_ra"][file.name]
    )

train = file_train.read_text().splitlines()
test = file_test.read_text().splitlines()

assert len(train) == len(set(train)) == 2561
assert len(test) == len(set(test)) == 641
assert not set(train) & set(test)

vcf_goc = goc / (
    f"data/raw/1kGP_high_coverage_Illumina.chr{nst}"
    ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)

vcf_train = thu_muc / f"chr{nst}_train.vcf.gz"
prefix = thu_muc / f"chr{nst}_train_gon"
file_bien_the = thu_muc / f"chr{nst}_variants.tsv"

assert vcf_goc.is_file()

for file in [vcf_train, file_bien_the] + [
    prefix.with_suffix(duoi)
    for duoi in [".pgen", ".pvar", ".psam"]
]:
    if file.exists():
        raise FileExistsError(file)

def chay_lenh(lenh):
    bat_dau = perf_counter()
    subprocess.run(lenh, check=True, cwd=goc)
    return perf_counter() - bat_dau

# Trích xuất SNP và mẫu training
t1 = chay_lenh([
    bcftools, "view",
    "-m2", "-M2", "-v", "snps",
    "-S", str(file_train), "-I",
    "--threads", "2", "-Oz",
    "-o", str(vcf_train), str(vcf_goc)
])

# Chuyển sang PGEN, không lưu INFO
t2 = chay_lenh([
    plink, "--vcf", str(vcf_train),
    "--double-id", "--snps-only", "just-acgt",
    "--set-all-var-ids", "@:#:$r:$a",
    "--make-pgen", "pvar-cols=-info",
    "--threads", "4", "--memory", "2048",
    "--out", str(prefix)
])

t3 = chay_lenh([
    plink, "--pfile", str(prefix),
    "--validate", "--threads", "4", "--memory", "2048",
    "--out", str(thu_muc / f"kiem_tra_chr{nst}")
])

# Đối chiếu thứ tự mẫu
mau_vcf = subprocess.check_output(
    [bcftools, "query", "-l", str(vcf_train)],
    text=True, encoding="utf-8"
).splitlines()

with prefix.with_suffix(".psam").open() as f:
    cot = f.readline().lstrip("#").split().index("IID")
    mau_pgen = [dong.split()[cot] for dong in f if dong.strip()]

assert mau_vcf == mau_pgen
assert len(mau_pgen) == len(set(mau_pgen)) == 2561
assert set(mau_pgen) == set(train)
assert not set(mau_pgen) & set(test)

# Trích xuất thông tin biến thể để đối chiếu PVAR
t4 = chay_lenh([
    bcftools, "query",
    "-f", r"%CHROM\t%POS\t%REF\t%ALT\n",
    "-o", str(file_bien_the), str(vcf_train)
])

def doc_pvar(file):
    with file.open() as f:
        for dong in f:
            if not dong.startswith("#"):
                yield dong.split()[:5]

so_snp = 0
so_id_trung = 0
so_vi_tri_nhieu_record = 0
pos_truoc = None
id_tai_pos = set()
so_record = 0

with file_bien_the.open() as f:
    for dong, pvar in zip_longest(
        f, doc_pvar(prefix.with_suffix(".pvar"))
    ):
        assert dong is not None and pvar is not None

        chrom, pos, ref, alt = dong.split()
        chrom = chrom.removeprefix("chr")

        assert chrom == str(nst)
        assert ref in "ACGT" and len(ref) == 1
        assert alt in "ACGT" and len(alt) == 1
        assert ref != alt

        vid = f"{chrom}:{pos}:{ref}:{alt}"
        assert pvar == [chrom, pos, vid, ref, alt]

        pos = int(pos)
        if pos != pos_truoc:
            if so_record > 1:
                so_vi_tri_nhieu_record += 1
            if pos_truoc is not None:
                assert pos > pos_truoc
            pos_truoc = pos
            id_tai_pos.clear()
            so_record = 0

        if vid in id_tai_pos:
            so_id_trung += 1

        id_tai_pos.add(vid)
        so_record += 1
        so_snp += 1

if so_record > 1:
    so_vi_tri_nhieu_record += 1

assert so_snp > 0

print(f"\nchr{nst}")
print("Số cá thể:", len(mau_pgen))
print("Số SNP:", so_snp)
print("Số ID lặp:", so_id_trung)
print("Số vị trí nhiều record:", so_vi_tri_nhieu_record)
print(f"Trích xuất VCF: {t1:.2f} giây")
print(f"Tạo PGEN: {t2:.2f} giây")
print(f"Validate PGEN: {t3:.2f} giây")
print(f"Query biến thể: {t4:.2f} giây")

for duoi in [".pgen", ".pvar", ".psam"]:
    file = prefix.with_suffix(duoi)
    print(file.name, round(file.stat().st_size / 1024**2, 2), "MiB")

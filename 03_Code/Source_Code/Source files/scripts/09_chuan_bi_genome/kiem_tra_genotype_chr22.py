
from pathlib import Path
from itertools import zip_longest
import gzip
import hashlib

def tim_thu_muc_goc():
    for p in Path(__file__).resolve().parents:
        if all((p / ten).is_dir() for ten in
               ["data", "configs", "scripts", "metadata"]):
            return p
    raise FileNotFoundError("Không tìm thấy thư mục gốc")

goc = tim_thu_muc_goc()
thu_muc = goc / "data/processed/genome_train"
thu_muc_split = goc / "data/processed/splits"

train = (thu_muc_split / "train_samples.txt").read_text().splitlines()
test = (thu_muc_split / "test_samples.txt").read_text().splitlines()

def doc_psam(file):
    with file.open(encoding="utf-8") as f:
        cac_cot = f.readline().lstrip("#").split()
        cot_iid = cac_cot.index("IID")
        return [dong.split()[cot_iid] for dong in f if dong.strip()]

mau_goc = doc_psam(thu_muc / "chr22_train.psam")
mau_gon = doc_psam(thu_muc / "chr22_train_gon.psam")

assert len(mau_gon) == len(set(mau_gon)) == 2561
assert set(mau_gon) == set(train)
assert not set(mau_gon) & set(test)
assert mau_goc == mau_gon

print("Số cá thể:", len(mau_gon))
print("Cá thể Test:", len(set(mau_gon) & set(test)))

# Đọc từng record, không đưa toàn bộ genome vào RAM
def doc_pvar(file):
    with file.open(encoding="utf-8") as f:
        for dong in f:
            if not dong.startswith("#"):
                yield dong.split(maxsplit=5)[:5]

def doc_vcf(file):
    with gzip.open(file, "rt", encoding="utf-8") as f:
        for dong in f:
            if dong.startswith("##"):
                continue
            if dong.startswith("#CHROM"):
                assert dong.strip().split("\t")[9:] == mau_gon
                continue

            yield dong.split("\t", 5)[:5]

so_snp = 0
so_id_trung = 0
so_vi_tri_nhieu_record = 0
vi_tri_truoc = None
id_tai_vi_tri = set()
so_record_vi_tri = 0

vcf = doc_vcf(thu_muc / "chr22_train.vcf.gz")
pvar_goc = doc_pvar(thu_muc / "chr22_train.pvar")
pvar_gon = doc_pvar(thu_muc / "chr22_train_gon.pvar")

for dong_vcf, dong_goc, dong_gon in zip_longest(vcf, pvar_goc, pvar_gon):
    assert dong_vcf is not None
    assert dong_goc is not None
    assert dong_gon is not None
    assert dong_goc == dong_gon

    chrom, pos, vid, ref, alt = dong_gon
    chrom_vcf, pos_vcf, _, ref_vcf, alt_vcf = dong_vcf

    assert chrom == chrom_vcf.removeprefix("chr") == "22"
    assert (pos, ref, alt) == (pos_vcf, ref_vcf, alt_vcf)
    assert ref in {"A", "C", "G", "T"}
    assert alt in {"A", "C", "G", "T"}
    assert ref != alt
    assert vid == f"{chrom}:{pos}:{ref}:{alt}"

    pos = int(pos)
    if pos != vi_tri_truoc:
        if so_record_vi_tri > 1:
            so_vi_tri_nhieu_record += 1
        if vi_tri_truoc is not None:
            assert pos > vi_tri_truoc
        vi_tri_truoc = pos
        id_tai_vi_tri.clear()
        so_record_vi_tri = 0

    if vid in id_tai_vi_tri:
        so_id_trung += 1

    id_tai_vi_tri.add(vid)
    so_record_vi_tri += 1
    so_snp += 1

if so_record_vi_tri > 1:
    so_vi_tri_nhieu_record += 1

assert so_snp == 925730

print("Số SNP:", so_snp)
print("Số record có ID lặp:", so_id_trung)
print("Số vị trí có nhiều record:", so_vi_tri_nhieu_record)

def tinh_sha256(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        while khoi := f.read(1024 * 1024):
            h.update(khoi)
    return h.hexdigest()

hash_goc = tinh_sha256(thu_muc / "chr22_train.pgen")
hash_gon = tinh_sha256(thu_muc / "chr22_train_gon.pgen")

print("SHA256 PGEN giống nhau:", hash_goc == hash_gon)

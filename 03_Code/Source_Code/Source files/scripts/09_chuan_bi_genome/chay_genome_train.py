from pathlib import Path
from itertools import zip_longest
from time import perf_counter
from tempfile import TemporaryDirectory
import subprocess
import hashlib
import shutil
import json
import csv
import sys

def tim_thu_muc_goc():
    for p in Path(__file__).resolve().parents:
        if all((p / ten).is_dir() for ten in
               ["data", "configs", "scripts", "metadata"]):
            return p
    raise FileNotFoundError("Không tìm thấy thư mục gốc")

goc = tim_thu_muc_goc()
thu_muc = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"
bao_cao = thu_muc / "bao_cao"
bao_cao.mkdir(exist_ok=True)

bcftools = r"C:\msys64\ucrt64\bin\bcftools.exe"
plink = goc / "tools/plink2/plink2.exe"
script = Path(__file__).with_name("chuan_bi_genotype_nst.py")

def tinh_sha256(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        while khoi := f.read(1024 * 1024):
            h.update(khoi)
    return h.hexdigest()

# Kiểm tra thiết kế thực nghiệm đã cố định
cau_hinh = json.loads(
    (splits / "khoa_thiet_ke_thuc_nghiem.json").read_text(encoding="utf-8")
)

for ten, ma_bam in cau_hinh["SHA256_file_dau_vao"].items():
    assert tinh_sha256(goc / ten) == ma_bam, ten

train = set((splits / "train_samples.txt").read_text().splitlines())
test = set((splits / "test_samples.txt").read_text().splitlines())

assert len(train) == 2561
assert len(test) == 641
assert not train & test

def doc_pvar(file):
    with file.open() as f:
        for dong in f:
            if not dong.startswith("#"):
                yield dong.split()[:5]

# Đối chiếu lại các NST đã xử lý trước đó
def kiem_tra_du_lieu_cu(nst, prefix, vcf):
    subprocess.run([
        str(plink), "--pfile", str(prefix),
        "--validate", "--threads", "4", "--memory", "2048",
        "--out", str(bao_cao / f"chr{nst}_validate")
    ], check=True, cwd=goc)

    with TemporaryDirectory(dir=bao_cao) as tam:
        file_tsv = Path(tam) / "variants.tsv"

        subprocess.run([
            bcftools, "query",
            "-f", r"%CHROM\t%POS\t%REF\t%ALT\n",
            "-o", str(file_tsv), str(vcf)
        ], check=True, cwd=goc)

        with file_tsv.open() as f:
            for dong, pvar in zip_longest(
                f, doc_pvar(prefix.with_suffix(".pvar"))
            ):
                assert dong is not None and pvar is not None
                chrom, pos, ref, alt = dong.split()
                chrom = chrom.removeprefix("chr")
                vid = f"{chrom}:{pos}:{ref}:{alt}"
                assert pvar == [chrom, pos, vid, ref, alt]

# Thống kê bộ PGEN
def thong_ke_nst(nst, prefix, vcf):
    with prefix.with_suffix(".psam").open() as f:
        cot = f.readline().lstrip("#").split().index("IID")
        mau = [dong.split()[cot] for dong in f if dong.strip()]

    mau_vcf = subprocess.check_output(
        [bcftools, "query", "-l", str(vcf)],
        text=True, encoding="utf-8"
    ).splitlines()

    assert mau == mau_vcf
    assert len(mau) == len(set(mau)) == 2561
    assert set(mau) == train
    assert not set(mau) & test

    so_snp = 0
    so_id_lap = 0
    so_vi_tri_nhieu_record = 0
    pos_truoc = None
    id_tai_pos = set()
    so_record = 0

    for chrom, pos, vid, ref, alt in doc_pvar(
        prefix.with_suffix(".pvar")
    ):
        assert chrom == str(nst)
        assert ref in {"A", "C", "G", "T"}
        assert alt in {"A", "C", "G", "T"}
        assert ref != alt
        assert vid == f"{chrom}:{pos}:{ref}:{alt}"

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
            so_id_lap += 1

        id_tai_pos.add(vid)
        so_record += 1
        so_snp += 1

    if so_record > 1:
        so_vi_tri_nhieu_record += 1

    assert so_snp > 0

    return {
        "NST": nst,
        "So_ca_the": len(mau),
        "So_SNP": so_snp,
        "So_ID_lap": so_id_lap,
        "So_vi_tri_nhieu_record": so_vi_tri_nhieu_record,
        "PGEN_MiB": round(
            prefix.with_suffix(".pgen").stat().st_size / 1024**2, 4
        ),
        "PVAR_MiB": round(
            prefix.with_suffix(".pvar").stat().st_size / 1024**2, 4
        ),
        "PSAM_MiB": round(
            prefix.with_suffix(".psam").stat().st_size / 1024**2, 4
        )
    }

# Xử lý chr2 và chr22 trước, sau đó các NST còn lại
danh_sach_nst = [2, 22] + [
    i for i in range(1, 23) if i not in {2, 22}
]

ket_qua = []
bat_dau = perf_counter()

for nst in danh_sach_nst:
    prefix = thu_muc / f"chr{nst}_train_gon"
    vcf = thu_muc / f"chr{nst}_train.vcf.gz"
    checkpoint = bao_cao / f"chr{nst}.json"

    cac_file = [
        prefix.with_suffix(duoi)
        for duoi in [".pgen", ".pvar", ".psam"]
    ]

    # Kiểm tra checkpoint trước khi bỏ qua NST
    if checkpoint.exists():
        thong_tin = json.loads(checkpoint.read_text(encoding="utf-8"))
        assert thong_tin["Thong_ke"]["NST"] == nst

        for file in cac_file:
            assert tinh_sha256(file) == thong_tin["SHA256"][file.name]

        ket_qua.append(thong_tin["Thong_ke"])
        print(f"chr{nst}: checkpoint khớp", flush=True)
        continue

    t = perf_counter()
    print(f"chr{nst}: xử lý", flush=True)

    if nst in {1, 2, 22}:
        assert all(file.is_file() for file in cac_file)
        assert vcf.is_file()
        kiem_tra_du_lieu_cu(nst, prefix, vcf)
    else:
        if any(file.exists() for file in cac_file) or vcf.exists():
            raise RuntimeError(f"chr{nst} có dữ liệu chưa được xác nhận")

        if shutil.disk_usage(thu_muc).free < 30 * 1024**3:
            raise RuntimeError("Ổ đĩa còn dưới 30 GiB")

        with (bao_cao / f"chr{nst}_xu_ly.log").open("w") as log:
            subprocess.run([
                sys.executable, str(script), str(nst)
            ], stdout=log, stderr=subprocess.STDOUT,
                check=True, cwd=goc)

    thong_ke = thong_ke_nst(nst, prefix, vcf)

    if nst == 1:
        assert thong_ke["So_SNP"] == 5013617
    elif nst == 2:
        assert thong_ke["So_SNP"] == 5318178
    elif nst == 22:
        assert thong_ke["So_SNP"] == 925730

    thong_ke["Thoi_gian_s"] = round(perf_counter() - t, 2)
    thong_ke["Nguon_xu_ly"] = (
        "Kiem_tra_lai" if nst in {1, 2, 22} else "Tao_moi"
    )

    thong_tin = {
        "Thong_ke": thong_ke,
        "SHA256": {
            file.name: tinh_sha256(file)
            for file in cac_file
        }
    }

    file_tam = checkpoint.with_suffix(".tmp")
    file_tam.write_text(
        json.dumps(thong_tin, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    file_tam.replace(checkpoint)

    ket_qua.append(thong_ke)

    print(
        f"chr{nst}: {thong_ke['So_SNP']:,} SNP,"
        f" {thong_ke['Thoi_gian_s']} giây",
        flush=True
    )

# Tổng hợp kết quả 22 NST
ket_qua.sort(key=lambda d: d["NST"])
assert len(ket_qua) == 22
assert {d["NST"] for d in ket_qua} == set(range(1, 23))

with (bao_cao / "thong_ke_genome_train.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(ket_qua[0]))
    writer.writeheader()
    writer.writerows(ket_qua)

tong_snp = sum(d["So_SNP"] for d in ket_qua)
tong_dung_luong = sum(
    d["PGEN_MiB"] + d["PVAR_MiB"] + d["PSAM_MiB"]
    for d in ket_qua
)

print("\nSố NST:", len(ket_qua))
print("Số cá thể:", len(train))
print("Tổng SNP:", f"{tong_snp:,}")
print("Tổng ID lặp:", sum(d["So_ID_lap"] for d in ket_qua))
print("Tổng vị trí nhiều record:",
      sum(d["So_vi_tri_nhieu_record"] for d in ket_qua))
print("Dung lượng PGEN + PVAR + PSAM:",
      round(tong_dung_luong / 1024, 3), "GiB")
print("Thời gian phiên chạy:",
      round((perf_counter() - bat_dau) / 60, 2), "phút")
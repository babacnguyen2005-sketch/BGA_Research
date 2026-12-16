from pathlib import Path
from itertools import groupby
from collections import Counter
import subprocess
import hashlib
import json
import csv
import sys

goc = Path(__file__).resolve().parents[2]
nst = int(sys.argv[1])
assert 1 <= nst <= 22

bcftools = r"C:\msys64\ucrt64\bin\bcftools.exe"
genome = goc / "data/processed/genome_train"
dau_ra = goc / "data/processed/qc_genome/cau_truc"
dau_ra.mkdir(parents=True, exist_ok=True)

pvar = genome / f"chr{nst}_train_gon.pvar"
vcf = goc / (
    f"data/raw/1kGP_high_coverage_Illumina.chr{nst}"
    ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)
file_panel = goc / "data/processed/panels/manifest_ket_hop170_chinh_thuc.csv"

def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

# Cố định quy tắc trước khi kiểm kê
quy_tac = {
    "Nguong_loai_pct": 2.0,
    "Mau_so": "Tong_SNP_record_PVAR",
    "A": "Mot record PVAR va mot record VCF",
    "B1": "Mot record PVAR, co record thua khong phai SNP",
    "B2": "Mot record PVAR, record thua deu la SNP",
    "C": "Nhieu record PVAR tai cung POS",
    "Duplicate": {
        "SNP": "Dung neu trung CHROM:POS:REF:ALT",
        "SV": "Kiem tra ID, SVTYPE, END, SVLEN",
        "Record_giong_het": "Dung neu trung toan bo record",
        "Chua_phan_biet": "Dung de kiem tra"
},
    "Duoi_nguong": "Co_the_loai_B1_B2_C",
    "Tu_nguong_tro_len": "Xem_xet_truoc_khi_loc",
    "Panel_tham_chieu": "Thong_ke_rieng_khong_sua_manifest",
    "Pham_vi": "Cung_POS_GRCh38"
}

file_quy_tac = dau_ra / "quy_tac_loc_cau_truc_v2.json"
noi_dung = json.dumps(quy_tac, indent=4).encode("utf-8")

if file_quy_tac.exists():
    assert file_quy_tac.read_bytes() == noi_dung
else:
    file_quy_tac.write_bytes(noi_dung)

checkpoint = json.loads(
    (genome / f"bao_cao/chr{nst}.json").read_text(encoding="utf-8")
)

hash_pvar = tinh_sha256(pvar)
assert hash_pvar == checkpoint["SHA256"][pvar.name]

# Đọc panel tham chiếu theo khóa biến thể
panel = {}
cac_panel = ["Gabara5", "Kidd55", "Seldin128"]

with file_panel.open(encoding="utf-8-sig", newline="") as f:
    manifest = list(csv.DictReader(f))

assert len(manifest) == 170

for d in manifest:
    chrom = d["CHROM"].removeprefix("chr")
    khoa = (chrom, int(d["POS"]), d["REF"], d["ALT"])
    assert khoa not in panel
    panel[khoa] = d

assert len(panel) == 170

for ten, so_snp in zip(cac_panel, [5, 55, 128]):
    assert sum(d[ten] == "1" for d in manifest) == so_snp

panel_nst = {k for k in panel if k[0] == str(nst)}

def doc_pvar(f):
    for dong in f:
        if dong.startswith("#"):
            continue
        chrom, pos, vid, ref, alt = dong.split()[:5]
        assert chrom == str(nst)
        assert vid == f"{chrom}:{pos}:{ref}:{alt}"
        yield int(pos), vid, ref, alt

def doc_vcf(f):
    for dong in f:
        chrom, pos, ref, alt, loai, svtype = dong.rstrip("\n").split("\t")
        assert chrom.removeprefix("chr") == str(nst)
        yield int(pos), ref, alt, loai, svtype

def nhom_theo_pos(records):
    pos_truoc = 0
    for pos, nhom in groupby(records, key=lambda d: d[0]):
        assert pos > pos_truoc
        yield pos, list(nhom)
        pos_truoc = pos

# Kiểm tra SNP theo TYPE của bcftools
def la_snp(record):
    return record[3] == "SNP" and record[4] in {"", "."}

cac_nhan = ["A", "B1", "B2", "C"]
dem_locus = Counter({nhan: 0 for nhan in cac_nhan})
dem_snp = Counter({nhan: 0 for nhan in cac_nhan})
dem_vcf = Counter()
dem_loai_vcf = Counter()
dem_svtype = Counter()
dem_panel = Counter()

so_lap_vcf = 0
so_lap_pvar = 0
so_b1_hon_hop = 0
vi_tri_lap = {}
panel_da_gap = set()

file_loai = dau_ra / f"chr{nst}_de_xuat_loai.tsv"
file_panel_nst = dau_ra / f"chr{nst}_panel.tsv"
file_bao_cao = dau_ra / f"chr{nst}_kiem_ke.json"

if file_bao_cao.exists():
    raise FileExistsError(file_bao_cao)

tam_loai = file_loai.with_suffix(".tmp")
tam_panel = file_panel_nst.with_suffix(".tmp")

lenh = [
    bcftools, "query", "-u",
    "-f", r"%CHROM\t%POS\t%REF\t%ALT\t%TYPE\t%INFO/SVTYPE\n",
    str(vcf)
]

with pvar.open(encoding="utf-8") as f_pvar, \
        tam_loai.open("w", encoding="utf-8", newline="") as f_loai, \
        tam_panel.open("w", encoding="utf-8", newline="") as f_panel:

    writer_loai = csv.writer(f_loai, delimiter="\t")
    writer_panel = csv.writer(f_panel, delimiter="\t")

    writer_loai.writerow([
        "VariantID", "Nhan", "So_record_PVAR",
        "So_record_VCF", "Loai_record_thua",
        "Gabara5", "Kidd55", "Seldin128"
    ])

    writer_panel.writerow([
        "rsid", "VariantID", "Nhan",
        "Gabara5", "Kidd55", "Seldin128"
    ])

    nhom_pvar = nhom_theo_pos(doc_pvar(f_pvar))
    ung_vien = next(nhom_pvar, None)

    tien_trinh = subprocess.Popen(
        lenh, stdout=subprocess.PIPE,
        text=True, encoding="utf-8"
    )

    try:
        for pos_vcf, rv in nhom_theo_pos(doc_vcf(tien_trinh.stdout)):
            # Kiểm kê mọi record VCF, kể cả locus không có SNP ứng viên
            dem_vcf["So_locus"] += 1
            dem_vcf["So_record"] += len(rv)

            for _, ref, alt, loai, svtype in rv:
                dem_loai_vcf[loai] += 1
                if svtype not in {"", "."}:
                    dem_svtype[svtype] += 1

            allele_vcf = Counter((r[1], r[2]) for r in rv)
            for allele, n in allele_vcf.items():
                if n > 1:
                    so_lap_vcf += n - 1
                    vi_tri_lap[pos_vcf] = allele_vcf.copy()

            if ung_vien is None:
                continue

            pos_pvar, rp = ung_vien
            assert pos_vcf <= pos_pvar, pos_pvar

            if pos_vcf < pos_pvar:
                continue

            allele_pvar = Counter((r[2], r[3]) for r in rp)
            so_lap_pvar += sum(n - 1 for n in allele_pvar.values())

            for allele, n in allele_pvar.items():
                assert allele_vcf[allele] >= n

            # Tìm các record VCF không xuất hiện trong PVAR
            con_lai = allele_pvar.copy()
            record_thua = []

            for r in rv:
                allele = (r[1], r[2])
                if con_lai[allele] > 0:
                    con_lai[allele] -= 1
                else:
                    record_thua.append(r)

            n_pvar = len(rp)
            n_vcf = len(rv)
            assert len(record_thua) == n_vcf - n_pvar

            if n_pvar > 1:
                nhan = "C"
            elif n_vcf == 1:
                nhan = "A"
            elif all(la_snp(r) for r in record_thua):
                nhan = "B2"
            else:
                nhan = "B1"
                if any(la_snp(r) for r in record_thua):
                    so_b1_hon_hop += 1

            dem_locus[nhan] += 1
            dem_snp[nhan] += n_pvar

            loai_thua = ";".join(sorted({
                r[3] if r[4] in {"", "."}
                else f"{r[3]}:{r[4]}"
                for r in record_thua
            }))

            for _, vid, ref, alt in rp:
                khoa = (str(nst), pos_pvar, ref, alt)
                d = panel.get(khoa, {})
                thanh_vien = [d.get(ten, "0") for ten in cac_panel]

                if d:
                    assert khoa not in panel_da_gap
                    panel_da_gap.add(khoa)

                    writer_panel.writerow([
                        d["rsid"], vid, nhan, *thanh_vien
                    ])

                    for ten in cac_panel:
                        if d[ten] == "1":
                            dem_panel[(ten, nhan)] += 1

                if nhan != "A":
                    writer_loai.writerow([
                        vid, nhan, n_pvar, n_vcf,
                        loai_thua, *thanh_vien
                    ])

            ung_vien = next(nhom_pvar, None)

        assert tien_trinh.wait() == 0
        assert ung_vien is None

    finally:
        if tien_trinh.poll() is None:
            tien_trinh.kill()
        tien_trinh.wait()
        tien_trinh.stdout.close()

# Kiểm tra toàn bộ nội dung tại các vị trí trùng khóa
tabix = r"C:\msys64\ucrt64\bin\tabix.exe"

so_lap_snp = 0
so_lap_sv = 0
so_lap_het = 0
so_chua_phan_biet = 0
chi_tiet_lap = []

for pos, allele_du_kien in sorted(vi_tri_lap.items()):
    ket_qua = subprocess.check_output([
        tabix, str(vcf), f"chr{nst}:{pos}-{pos}"
    ], text=True, encoding="utf-8")

    cac_dong = [
        dong for dong in ket_qua.splitlines()
        if int(dong.split("\t", 2)[1]) == pos
    ]

    dem_record = Counter(cac_dong)
    so_lap_het += sum(n - 1 for n in dem_record.values())

    theo_allele = {}

    for dong in cac_dong:
        cot = dong.split("\t", 8)
        chrom, toa_do, vid, ref, alt = cot[:5]

        assert chrom.removeprefix("chr") == str(nst)

        info = dict(
            truong.split("=", 1)
            for truong in cot[7].split(";")
            if "=" in truong
        )

        theo_allele.setdefault((ref, alt), []).append({
            "ID": vid,
            "SVTYPE": info.get("SVTYPE", "."),
            "END": info.get("END", "."),
            "SVLEN": info.get("SVLEN", ".")
        })

    assert Counter({
        k: len(v) for k, v in theo_allele.items()
    }) == allele_du_kien

    for (ref, alt), records in theo_allele.items():
        n = len(records)
        if n == 1:
            continue

        la_snp_acgt = (
            ref in {"A", "C", "G", "T"}
            and alt in {"A", "C", "G", "T"}
        )

        la_sv = (
            alt.startswith("<") and alt.endswith(">")
            and all(r["SVTYPE"] != "." for r in records)
        )

        if la_snp_acgt:
            so_lap_snp += n - 1
            nhan_lap = "SNP_trung_khoa"

        elif la_sv:
            so_lap_sv += n - 1

            ids = {r["ID"] for r in records}
            cau_truc = {
                (r["SVTYPE"], r["END"], r["SVLEN"])
                for r in records
            }

            phan_biet_duoc = (
                len(ids) == n
                and "." not in ids
                and len(cau_truc) == n
                and all(
                    r["END"] != "." and r["SVLEN"] != "."
                    for r in records
                )
            )

            if phan_biet_duoc:
                nhan_lap = "SV_phan_biet_duoc"
            else:
                nhan_lap = "SV_chua_phan_biet"
                so_chua_phan_biet += n - 1

        else:
            nhan_lap = "Trung_khoa_khac"
            so_chua_phan_biet += n - 1

        for r in records:
            chi_tiet_lap.append({
                "CHROM": nst,
                "POS": pos,
                "REF": ref,
                "ALT": alt,
                **r,
                "Nhan": nhan_lap
            })

file_lap = dau_ra / f"chr{nst}_chi_tiet_trung_khoa.tsv"

with file_lap.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "CHROM", "POS", "REF", "ALT", "ID",
            "SVTYPE", "END", "SVLEN", "Nhan"
        ],
        delimiter="\t"
    )
    writer.writeheader()
    writer.writerows(chi_tiet_lap)

print("Record trùng khóa VCF:", so_lap_vcf)
print("SNP trùng khóa:", so_lap_snp)
print("SV trùng khóa:", so_lap_sv)
print("Record lặp hoàn toàn:", so_lap_het)
print("Record chưa phân biệt được:", so_chua_phan_biet)
print("Record lặp trong PVAR:", so_lap_pvar)

assert so_lap_het == 0
assert so_lap_snp == 0
assert so_chua_phan_biet == 0
assert so_lap_pvar == 0
assert panel_da_gap == panel_nst

# Kiểm chứng tổng số record
tong_snp = sum(dem_snp.values())
tong_locus = sum(dem_locus.values())
so_loai = sum(dem_snp[n] for n in ["B1", "B2", "C"])
locus_loai = sum(dem_locus[n] for n in ["B1", "B2", "C"])

assert tong_snp == checkpoint["Thong_ke"]["So_SNP"]
assert dem_locus["C"] == checkpoint["Thong_ke"]["So_vi_tri_nhieu_record"]
assert sum(dem_loai_vcf.values()) == dem_vcf["So_record"]
assert tong_snp == dem_snp["A"] + so_loai

ty_le_snp = 100 * so_loai / tong_snp
ty_le_locus = 100 * locus_loai / tong_locus

# Chỉ công nhận file sau khi kiểm chứng
tam_loai.replace(file_loai)
tam_panel.replace(file_panel_nst)

bao_cao = {
    "NST": nst,
    "Tong_record_VCF": dem_vcf["So_record"],
    "Tong_locus_VCF": dem_vcf["So_locus"],
    "Loai_record_VCF": dict(dem_loai_vcf),
    "SVTYPE": dict(dem_svtype),
    "Tong_SNP_PVAR": tong_snp,
    "Tong_locus_PVAR": tong_locus,
    "So_locus_theo_nhan": dict(dem_locus),
    "So_SNP_theo_nhan": dict(dem_snp),
    "B1_hon_hop": so_b1_hon_hop,
    "Trung_khoa_VCF": so_lap_vcf,
    "Duplicate_SNP": so_lap_snp,
    "Trung_khoa_SV": so_lap_sv,
    "Duplicate_record_VCF": so_lap_het,
    "Trung_khoa_chua_phan_biet": so_chua_phan_biet,
    "Duplicate_PVAR": so_lap_pvar,
    "SNP_de_xuat_loai": so_loai,
    "Ty_le_SNP_loai_pct": ty_le_snp,
    "Ty_le_locus_loai_pct": ty_le_locus,
    "Panel": {
        ten: {n: dem_panel[(ten, n)] for n in cac_nhan}
        for ten in cac_panel
    },
    "SHA256": {
        "VCF": tinh_sha256(vcf),
        "PVAR": hash_pvar,
        "Manifest_panel": tinh_sha256(file_panel),
        "Quy_tac": tinh_sha256(file_quy_tac),
        file_loai.name: tinh_sha256(file_loai),
        file_panel_nst.name: tinh_sha256(file_panel_nst),
        file_lap.name: tinh_sha256(file_lap)
    }
}

file_bao_cao.write_text(
    json.dumps(bao_cao, indent=4),
    encoding="utf-8"
)

print("\nTổng record VCF:", dem_vcf["So_record"])
print("Tổng locus VCF:", dem_vcf["So_locus"])

for loai, n in sorted(dem_loai_vcf.items()):
    print(loai, n)

print("SVTYPE:", dict(dem_svtype))
print("\nNhãn\tLocus\tSNP record")
for nhan in cac_nhan:
    print(nhan, dem_locus[nhan], dem_snp[nhan], sep="\t")

print("B1 hỗn hợp:", so_b1_hon_hop)
print("Tổng SNP:", tong_snp)
print("SNP đề xuất loại:", so_loai)
print("Tỷ lệ SNP loại:", round(ty_le_snp, 4), "%")
print("Tỷ lệ locus loại:", round(ty_le_locus, 4), "%")

print("\nPanel\tA\tB1\tB2\tC")
for ten in cac_panel:
    print(ten, *[dem_panel[(ten, n)] for n in cac_nhan], sep="\t")
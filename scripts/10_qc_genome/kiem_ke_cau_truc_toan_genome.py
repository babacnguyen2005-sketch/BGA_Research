from pathlib import Path
from collections import Counter
import subprocess
import hashlib
import json
import sys

goc = Path(__file__).resolve().parents[2]
thu_muc = goc / "data/processed/qc_genome/cau_truc"
genome = goc / "data/processed/genome_train"

script = Path(__file__).parent / "kiem_tra_cau_truc_locus.py"
quy_tac = thu_muc / "quy_tac_loc_cau_truc_v2.json"
manifest = goc / "data/processed/panels/manifest_ket_hop170_chinh_thuc.csv"

def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

hash_quy_tac = tinh_sha256(quy_tac)
hash_manifest = tinh_sha256(manifest)

cac_nhan = ["A", "B1", "B2", "C"]
cac_panel = ["Gabara5", "Kidd55", "Seldin128"]

dem_snp = Counter()
dem_locus = Counter()
dem_vcf = Counter()
dem_panel = {ten: Counter() for ten in cac_panel}
dem_duplicate = Counter()

tong_record_vcf = 0
tong_locus_vcf = 0

for nst in range(1, 23):
    file = thu_muc / f"chr{nst}_kiem_ke.json"

    if not file.exists():
        print(f"\nchr{nst}", flush=True)
        subprocess.run(
            [sys.executable, str(script), str(nst)],
            check=True
        )

    d = json.loads(file.read_text(encoding="utf-8"))

    assert d["NST"] == nst
    assert d["SHA256"]["Quy_tac"] == hash_quy_tac
    assert d["SHA256"]["Manifest_panel"] == hash_manifest

    for ten in [
        f"chr{nst}_de_xuat_loai.tsv",
        f"chr{nst}_panel.tsv",
        f"chr{nst}_chi_tiet_trung_khoa.tsv"
    ]:
        assert tinh_sha256(thu_muc / ten) == d["SHA256"][ten]

    checkpoint = json.loads(
        (genome / f"bao_cao/chr{nst}.json").read_text(encoding="utf-8")
    )

    pvar = genome / f"chr{nst}_train_gon.pvar"

    assert tinh_sha256(pvar) == d["SHA256"]["PVAR"]
    assert d["SHA256"]["PVAR"] == checkpoint["SHA256"][pvar.name]
    assert d["Tong_SNP_PVAR"] == checkpoint["Thong_ke"]["So_SNP"]

    for cot in [
        "Duplicate_SNP",
        "Duplicate_record_VCF",
        "Trung_khoa_chua_phan_biet",
        "Duplicate_PVAR"
    ]:
        assert d[cot] == 0
        dem_duplicate[cot] += d[cot]

    dem_duplicate["Trung_khoa_SV"] += d["Trung_khoa_SV"]

    dem_snp.update(d["So_SNP_theo_nhan"])
    dem_locus.update(d["So_locus_theo_nhan"])
    dem_vcf.update(d["Loai_record_VCF"])

    tong_record_vcf += d["Tong_record_VCF"]
    tong_locus_vcf += d["Tong_locus_VCF"]

    for ten in cac_panel:
        dem_panel[ten].update(d["Panel"][ten])

tong_snp = sum(dem_snp.values())
tong_locus = sum(dem_locus.values())
so_loai = sum(dem_snp[n] for n in ["B1", "B2", "C"])
locus_loai = sum(dem_locus[n] for n in ["B1", "B2", "C"])

assert tong_snp == 61599150
assert dem_locus["C"] == 621180
assert sum(dem_vcf.values()) == tong_record_vcf

for ten, so_snp in zip(cac_panel, [5, 55, 128]):
    assert sum(dem_panel[ten].values()) == so_snp

ty_le_snp = 100 * so_loai / tong_snp
ty_le_locus = 100 * locus_loai / tong_locus

nguong = json.loads(
    quy_tac.read_text(encoding="utf-8")
)["Nguong_loai_pct"]

quyet_dinh = (
    "Du_dieu_kien_nguong"
    if ty_le_snp < nguong
    else "Can_xem_xet"
)

bao_cao = {
    "So_NST": 22,
    "Tong_record_VCF": tong_record_vcf,
    "Tong_locus_VCF": tong_locus_vcf,
    "Loai_record_VCF": dict(dem_vcf),
    "Tong_SNP_PVAR": tong_snp,
    "Tong_locus_PVAR": tong_locus,
    "So_SNP_theo_nhan": dict(dem_snp),
    "So_locus_theo_nhan": dict(dem_locus),
    "Duplicate": dict(dem_duplicate),
    "SNP_de_xuat_loai": so_loai,
    "Ty_le_SNP_loai_pct": ty_le_snp,
    "Ty_le_locus_loai_pct": ty_le_locus,
    "Nguong_loai_pct": nguong,
    "Quyet_dinh": quyet_dinh,
    "Panel": {
        ten: dict(dem_panel[ten]) for ten in cac_panel
    },
    "SHA256_quy_tac": hash_quy_tac,
    "SHA256_manifest": hash_manifest
}

(thu_muc / "tong_hop_cau_truc_genome.json").write_text(
    json.dumps(bao_cao, indent=4),
    encoding="utf-8"
)

print("\nTổng record VCF:", tong_record_vcf)
print("Tổng locus VCF:", tong_locus_vcf)

for loai, n in sorted(dem_vcf.items()):
    print(loai, n)

print("\nDuplicate:")
for ten, n in dem_duplicate.items():
    print(ten, n)

print("\nNhãn\tLocus\tSNP record")
for nhan in cac_nhan:
    print(nhan, dem_locus[nhan], dem_snp[nhan], sep="\t")

print("Tổng SNP:", tong_snp)
print("SNP đề xuất loại:", so_loai)
print("Tỷ lệ SNP loại:", round(ty_le_snp, 4), "%")
print("Tỷ lệ locus loại:", round(ty_le_locus, 4), "%")
print("Quyết định:", quyet_dinh)

print("\nPanel\tA\tB1\tB2\tC")
for ten in cac_panel:
    print(
        ten,
        *[dem_panel[ten][n] for n in cac_nhan],
        sep="\t"
    )
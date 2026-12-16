
from pathlib import Path
import gzip
import pandas as pd
import shutil

# 1. Xac dinh duong dan
def tim_thu_muc_goc():

    for thu_muc in Path(__file__).resolve().parents:

        if all(
            (thu_muc / ten).is_dir()
            for ten in [
                "data", "configs", "scripts", "metadata"
            ]
        ):
            return thu_muc

    raise FileNotFoundError(
        "Khong tim thay thu muc goc du an."
    )

ROOT = tim_thu_muc_goc()
RAW = ROOT / "data" / "raw"

# 2. Khoi tao bien
reference_samples = None
records = []

# 3. Kiem tra 22 NST thuong
for chrom in range(1, 23):

    vcf_path = RAW / (
        f"1kGP_high_coverage_Illumina.chr{chrom}"
        ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )

    tbi_path = Path(str(vcf_path) + ".tbi")

    samples = []
    reference = "NOT_FOUND"
    contig = "NOT_FOUND"

    # 4. Doc header VCF
    with gzip.open(vcf_path, "rt") as f:

        for line in f:

            if line.startswith("##reference="):
                reference = line.strip()

            if line.startswith(
                f"##contig=<ID=chr{chrom},"
            ) or line.startswith(
                f"##contig=<ID={chrom},"
            ):
                contig = line.strip()

            if line.startswith("#CHROM"):
                samples = line.rstrip("\r\n").split("\t")[9:]
                break

    if not samples:
        raise ValueError(f"No samples in chr{chrom}")

    # 5. Lay chr1 lam moc doi chieu
    if reference_samples is None:
        reference_samples = samples.copy()

    # 6. So sanh danh sach va thu tu mau
    same_samples = set(samples) == set(reference_samples)
    same_order = samples == reference_samples
    unique_samples = len(samples) == len(set(samples))

    # 7. Kiem tra dinh dang TBI
    index_exists = tbi_path.is_file()
    index_magic_ok = False

    if index_exists:
        try:
            with gzip.open(tbi_path, "rb") as f:
                index_magic_ok = f.read(4) == b"TBI\x01"
        except (OSError, EOFError):
            index_magic_ok = False

    # 8. Luu ket qua
    records.append({
        "chrom": chrom,
        "samples": len(samples),
        "unique_samples": unique_samples,
        "same_samples": same_samples,
        "same_order": same_order,
        "index_exists": index_exists,
        "index_magic_ok": index_magic_ok,
        "reference": reference,
        "contig": contig
    })

# 9. Tao bang ket qua
df = pd.DataFrame(records)

print("=== HEADER AND INDEX AUDIT ===")

print(
    df[[
        "chrom",
        "samples",
        "unique_samples",
        "same_samples",
        "same_order",
        "index_exists",
        "index_magic_ok"
    ]].to_string(index=False)
)

print("\n=== GENOME REFERENCE ===")
print(df["reference"].unique())

print("\n=== CONTIG INFORMATION ===")
print(df[["chrom", "contig"]].to_string(index=False))

print("\n=== AVAILABLE TOOLS ===")
print("tabix:", shutil.which("tabix"))
print("bcftools:", shutil.which("bcftools"))

# 10. Luu bao cao
output = ROOT / "data/processed/header_manifest.csv"
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nSaved:", output)

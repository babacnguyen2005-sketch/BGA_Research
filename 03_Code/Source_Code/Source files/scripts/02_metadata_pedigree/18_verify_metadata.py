
from pathlib import Path
import pandas as pd
import gzip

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

META = ROOT / "metadata"
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"

# 2. Doc hai file metadata
ped = pd.read_csv(
    META / "1kGP.3202_samples.pedigree_info.txt",
    sep=r"\s+",
    dtype=str,
    keep_default_na=False
)

pop = pd.read_csv(
    META / "20130606_g1k_3202_samples_ped_population.txt",
    sep=r"\s+",
    dtype=str,
    keep_default_na=False
)

# 3. Chuan hoa ten cot
ped = ped.rename(columns={
    "sampleID": "SampleID",
    "fatherID": "FatherID",
    "motherID": "MotherID",
    "sex": "Sex"
})

# 4. Kiem tra kich thuoc va ID trung
print("=== METADATA OVERVIEW ===")

print("Pedigree shape:", ped.shape)
print("Population shape:", pop.shape)

print(
    "Pedigree duplicate IDs:",
    ped["SampleID"].duplicated().sum()
)

print(
    "Population duplicate IDs:",
    pop["SampleID"].duplicated().sum()
)

# 5. Lay Sample ID tu VCF chr1
vcf_path = RAW / (
    "1kGP_high_coverage_Illumina.chr1"
    ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)

with gzip.open(vcf_path, "rt") as f:
    for line in f:
        if line.startswith("#CHROM\t"):
            vcf_samples = line.strip().split("\t")[9:]
            break
    else:
        raise ValueError("VCF header not found")

# 6. So sanh Sample ID
vcf_ids = set(vcf_samples)
ped_ids = set(ped["SampleID"])
pop_ids = set(pop["SampleID"])

print("\n=== SAMPLE ID CHECK ===")

print("VCF samples:", len(vcf_ids))
print("Pedigree samples:", len(ped_ids))
print("Population samples:", len(pop_ids))

print("VCF vs Pedigree:", vcf_ids == ped_ids)
print("VCF vs Population:", vcf_ids == pop_ids)

print("Missing in Pedigree:", len(vcf_ids - ped_ids))
print("Missing in Population:", len(vcf_ids - pop_ids))

print("Extra in Pedigree:", len(ped_ids - vcf_ids))
print("Extra in Population:", len(pop_ids - vcf_ids))

# 7. Thong ke nhan quan the
print("\n=== POPULATION DISTRIBUTION ===")

print("Populations:", pop["Population"].nunique())
print("Superpopulations:", pop["Superpopulation"].nunique())

print(
    pop.groupby(
        ["Superpopulation", "Population"]
    ).size()
)

print("\n=== SUPERPOPULATION COUNTS ===")
print(pop["Superpopulation"].value_counts())

print("\n=== EMPTY OR UNKNOWN LABELS ===")

for col in ["Population", "Superpopulation"]:
    print(
        col,
        pop[col].isin(["", "0", "NA", "Unknown"]).sum()
    )

# 8. Ghep hai nguon metadata
merged = ped.merge(
    pop,
    on="SampleID",
    suffixes=("_ped", "_pop"),
    validate="one_to_one",
    how="outer",
    indicator=True
)

print("\n=== MERGE CHECK ===")
print(merged["_merge"].value_counts())

# Chi so sanh cac mau co trong ca hai file
common = merged[merged["_merge"] == "both"].copy()

# 9. Kiem tra su khac biet
print("\n=== METADATA DISAGREEMENTS ===")

for col in ["FatherID", "MotherID", "Sex"]:

    count = (
        common[f"{col}_ped"] !=
        common[f"{col}_pop"]
    ).sum()

    print(col, "disagreements:", count)

different = common[
    (common["FatherID_ped"] != common["FatherID_pop"])
    |
    (common["MotherID_ped"] != common["MotherID_pop"])
    |
    (common["Sex_ped"] != common["Sex_pop"])
]

print("Samples with disagreements:", len(different))

# 10. Kiem tra ID bo me nam ngoai VCF
print("\n=== PARENT ID CHECK ===")

for name, df in [("Pedigree", ped), ("Population", pop)]:
    for col in ["FatherID", "MotherID"]:
        outside = df[
            ~df[col].isin(vcf_ids | {"0"})
        ]

        print(
            name, col,
            "outside VCF:", len(outside)
        )

# 11. Thong ke quan he gia dinh
print("\n=== FAMILY INFORMATION ===")

print("Unique Family IDs:", pop["FamilyID"].nunique())

print(
    "Complete recorded trios:",
    (
        ped["FatherID"].isin(vcf_ids)
        &
        ped["MotherID"].isin(vcf_ids)
    ).sum()
)

print(
    "Samples with at least one recorded parent:",
    (
        (ped["FatherID"] != "0")
        |
        (ped["MotherID"] != "0")
    ).sum()
)

print("\nFamily size distribution:")
print(pop.groupby("FamilyID").size().value_counts().sort_index())

# 12. Luu bao cao kiem tra
OUT.mkdir(parents=True, exist_ok=True)

merged.to_csv(
    OUT / "metadata_comparison_3202.csv",
    index=False
)

different.to_csv(
    OUT / "metadata_disagreements_3202.csv",
    index=False
)

print("\n=== SAVED ===")
print(OUT / "metadata_comparison_3202.csv")
print(OUT / "metadata_disagreements_3202.csv")

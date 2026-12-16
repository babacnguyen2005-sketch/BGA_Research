"""
1. Đọc bản ghi biến thể đầu tiên của mỗi VCF bằng Python.
2. Lấy tọa độ của biến thể đó.
3. Sử dụng bcftools và TBI để truy vấn lại đúng tọa độ.
4. So sánh kết quả truy vấn với bản ghi gốc.
5. Lưu báo cáo kiểm tra.
"""

from pathlib import Path
import gzip
import subprocess
import pandas as pd

# 1. Duong dan du an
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

BCFTOOLS = Path(
    "C:/msys64/ucrt64/bin/bcftools.exe"
)

records = []

# 2. Kiem tra tung NST
for chrom in range(1, 23):

    vcf_path = RAW / (
        f"1kGP_high_coverage_Illumina.chr{chrom}"
        ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )

    # 3. Doc bien the dau tien tu VCF
    with gzip.open(vcf_path, "rt") as f:
        for line in f:
            if not line.startswith("#"):
                first = line.rstrip("\r\n").split("\t")[:5]
                break

    chromosome, pos, variant_id, ref, alt = first

    region = f"{chromosome}:{pos}-{pos}"

    # 4. Truy van bang index
    command = [
        str(BCFTOOLS),
        "query",
        "-r", region,
        "--regions-overlap", "0",
        "-f", r"%CHROM\t%POS\t%ID\t%REF\t%ALT\n",
        str(vcf_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    # 5. So sanh ket qua voi ban ghi goc
    returned = []

    for line in result.stdout.splitlines():
        returned.append(line.split("\t"))

    matched = first in returned

    query_ok = (
        result.returncode == 0
        and matched
    )

    records.append({
        "chrom": chrom,
        "region": region,
        "variant_id": variant_id,
        "returned_records": len(returned),
        "matched": matched,
        "query_ok": query_ok,
        "warning_or_error": result.stderr.strip()
    })

    print(
        f"chr{chrom}: "
        f"{'PASS' if query_ok else 'FAIL'} "
        f"| region={region}"
    )

# 6. Tong hop ket qua
df = pd.DataFrame(records)

print("\n=== SUMMARY ===")
print("Total chromosomes:", len(df))
print("Passed:", df["query_ok"].sum())
print("Failed:", (~df["query_ok"]).sum())

# 7. Luu ket qua
output = ROOT / "data/processed/index_query_manifest.csv"

df.to_csv(output, index=False)

print("Saved:", output)

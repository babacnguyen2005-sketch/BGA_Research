"""Verify the integrity of the 1000 Genomes high-coverage per-chromosome VCFs.

Checks performed per file:
  1. kiểm tra dung lượng tệp cục bộ so với kích thước tệp từ xa (nếu có)
  2. kiểm tra tiêu đề VCF (tìm dòng #CHROM và đếm số lượng mẫu)
  3. kiểm tra CRC (giải nén tệp và đếm số byte)

Outputs
-------
data/processed/raw_manifest.csv
"""

from __future__ import annotations

import argparse
import gzip
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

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
BASE_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/"
    "1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)

# tìm tệp trên máy tính 
def find_local(raw: Path, chrom: str, suffix: str = "") -> Path:
    return raw / (
        f"1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz{suffix}"
    )

# hàm kiểm tra kích thước tệp trên máy chủ từ xa
def remote_size(session: requests.Session, chrom: str) -> int | None:
    url = BASE_URL.format(chrom=chrom)
    for attempt in range(4):
        try:
            response = session.head(url, timeout=30, allow_redirects=True) # chỉ nhận header, không tải toàn bộ tệp
            if response.status_code == 200:
                return int(response.headers["Content-Length"])
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    return None

# hàm kiểm tra tệp cục bộ: kích thước, tiêu đề, CRC
def check_file(chrom: str, path: str, expected_size: int | None) -> dict:
    path = Path(path)
    result = {
        "chrom": chrom,
        "path": str(path),
        "local_bytes": path.stat().st_size if path.exists() else 0, # kích thước tệp cục bộ
        "remote_bytes": expected_size, # kích thước tệp từ xa
        "size_ok": expected_size is not None and path.exists() and path.stat().st_size == expected_size,
        "header_ok": False,
        "samples": 0,
        "crc_ok": False,
        "decompressed_bytes": 0,
        "seconds": 0.0,
        "error": "",
    }
    if not path.exists():
        result["error"] = "tệp không tồn tại"
        return result
    if expected_size is not None and not result["size_ok"]:
        result["error"] = "không khớp kích thước tệp cục bộ với kích thước tệp từ xa"
        return result

    started = time.time()
    # kiểm tra tiêu đề VCF và đếm số lượng mẫu, đồng thời kiểm tra CRC bằng cách giải nén tệp và đếm số byte
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("##"):
                    continue
                if line.startswith("#CHROM"):
                    result["samples"] = max(0, len(line.rstrip("\n").split("\t")) - 9)
                    result["header_ok"] = True
                    break
            else:
                result["error"] = "không tìm thấy dòng tiêu đề #CHROM trong tệp VCF"
        # kiểm tra CRC(nội dung) bằng cách giải nén tệp và đếm số byte
        total = 0
        with gzip.open(path, "rb") as fh:
            while True:
                block = fh.read(1 << 22)
                if not block:
                    break
                total += len(block)
        result["decompressed_bytes"] = total # tổng số byte sau khi giải nén
        result["crc_ok"] = True
    except Exception as exc:  # noqa: BLE001 - report any decompression/IO failure per file
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.time() - started, 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "raw_manifest.csv")
    parser.add_argument("--chroms", default="1-22", help="e.g. 1-22 or 5,6,8,13,21")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-remote", action="store_true", help="skip remote size check")
    parser.add_argument("--suffix", default="", help="filename suffix, e.g. .redownload")
    args = parser.parse_args()

    if "," in args.chroms:
        chroms = [c.strip() for c in args.chroms.split(",") if c.strip()]
    else:
        start, _, end = args.chroms.partition("-")
        chroms = [str(c) for c in range(int(start), int(end or start) + 1)]
    # xác định kích thước tệp từ xa (nếu không bỏ qua)
    expected: dict[str, int | None] = {}
    if args.no_remote:
        expected = {c: None for c in chroms}
    else:
        session = requests.Session()
        for chrom in chroms:
            size = remote_size(session, chrom)
            expected[chrom] = size
            print(f"remote chr{chrom}: {size}")
    # kiểm tra các tệp cục bộ song song
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for chrom in chroms:

            path = str(
                find_local(
                    args.raw,
                    chrom,
                    args.suffix
                )
            )

            future = pool.submit(
                check_file,
                chrom,
                path,
                expected[chrom]
            )

            futures[future] = chrom
        
        for future in as_completed(futures):
            chrom = futures[future]
            row = future.result()
            rows.append(row)
            status = "OK" if (row["size_ok"] and row["header_ok"] and row["crc_ok"]) else "FAIL"
            print(
                f"chr{chrom}: {status} | size={row['local_bytes']} | crc={row['crc_ok']} "
                f"| samples={row['samples']} | {row['seconds']}s | {row['error']}"
            )

    frame = pd.DataFrame(rows).sort_values("chrom", key=lambda s: s.astype(int))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    bad = frame[~(frame["size_ok"] & frame["header_ok"] & frame["crc_ok"])]
    print("\n=== SUMMARY ===")
    print(f"files checked: {len(frame)} | OK: {len(frame) - len(bad)} | FAIL: {len(bad)}")
    if len(bad):
        print("Failed chromosomes:", ", ".join(bad["chrom"].astype(str)))
    print("Manifest ->", args.out)


if __name__ == "__main__":
    main()

"""Tra tọa độ SNP trong VCF gốc trên máy nghiên cứu. Không nhận kiểu gen của người dùng."""

import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from functools import partial
from io import BytesIO
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore
from urllib.parse import urlsplit

import numpy as np


def checked(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Sai SHA-256 của {path.name}")
    return path


class Train:
    def __init__(self, repo):
        self.repo = repo.resolve()
        self.tool = os.environ.get("BCFTOOLS") or shutil.which("bcftools") or r"C:\msys64\ucrt64\bin\bcftools.exe"
        if not Path(self.tool).is_file():
            raise FileNotFoundError("Thiếu bcftools")
        root = self.repo / "data/processed"
        lock = json.loads((root / "nghien_cuu_cuoi/tong_hop/khoa_nghien_cuu.json").read_text(encoding="utf-8-sig"))
        design = "data/processed/splits/khoa_thiet_ke_thuc_nghiem.json"
        source = checked(self.repo / design, lock["Nguon"][design])
        self.version = lock["Nguon"][design][:12]
        hashes = json.loads(source.read_text(encoding="utf-8-sig"))["SHA256_file_dau_vao"]
        samples = "data/processed/splits/train_samples.txt"
        split = "data/processed/splits/chia_train_test.csv"
        self.samples = checked(self.repo / samples, hashes[samples])
        ids = self.samples.read_text(encoding="utf-8-sig").splitlines()
        with checked(self.repo / split, hashes[split]).open(encoding="utf-8-sig", newline="") as f:
            population = {r["SampleID"]: r["Population"] for r in csv.DictReader(f) if r["Tap"] == "Train"}
        self.labels = sorted(set(population.values()))
        if len(ids) != 2561 or set(ids) != set(population) or len(population) != 2561 or len(self.labels) != 26:
            raise ValueError("Tập Train không khớp thiết kế")
        self.classes = np.array([self.labels.index(population[i]) for i in ids])
        if np.bincount(self.classes).max() > 255:
            raise ValueError("Quá nhiều mẫu trong một lớp")

    def query(self, sites):
        by_chrom = defaultdict(set)
        for chrom, pos in sites:
            by_chrom[chrom].add(pos)
        result = {}
        for chrom, positions in by_chrom.items():
            path = self.repo / "data/raw" / f"1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
            with tempfile.TemporaryDirectory() as tmp:
                regions = Path(tmp) / "positions.tsv"
                regions.write_text("".join(f"chr{chrom}\t{pos}\t{pos}\n" for pos in sorted(positions)), encoding="ascii")
                cmd = [self.tool, "query", "--regions-overlap", "0", "-R", str(regions),
                       "-S", str(self.samples), "-f", r"%POS\t%REF\t%ALT[\t%GT]\n", str(path)]
                output = subprocess.run(cmd, capture_output=True, timeout=90, check=True).stdout
            for row in output.splitlines():
                pos, ref, alt, genotype = row.split(b"\t", 3)
                if ref not in (b"A", b"C", b"G", b"T") or alt not in (b"A", b"C", b"G", b"T"):
                    continue
                key = f"{chrom}:{int(pos)}:{ref.decode()}:{alt.decode()}"
                if len(genotype) + 1 != len(self.classes) * 4:
                    continue
                gt = np.frombuffer(genotype + b"\t", dtype=np.uint8).reshape(-1, 4)
                valid = ((gt[:, 0] == 48) | (gt[:, 0] == 49)) & ((gt[:, 2] == 48) | (gt[:, 2] == 49))
                valid &= ((gt[:, 1] == 47) | (gt[:, 1] == 124)) & (gt[:, 3] == 9)
                dose = (gt[:, 0] - 48) + (gt[:, 2] - 48)
                if not valid.any() or not np.any(dose[valid] > 0) or not np.any(dose[valid] < 2):
                    continue
                counts = np.bincount(3 * self.classes[valid] + dose[valid], minlength=78)
                result[key] = counts.astype(np.uint8).tobytes()
        return result


class Handler(SimpleHTTPRequestHandler):
    slots = BoundedSemaphore(1)

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def send_head(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if path in ("/", "/index.html"):
            page = (self.server.site / "index.html").read_text(encoding="utf-8-sig")
            page = page.replace('lang="vi"', 'lang="vi" data-local="true"', 1)
            page = page.replace("connect-src 'none'", "connect-src 'self'")
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return BytesIO(data)
        if path not in ("/app.js", "/analysis.js", "/style.css", "/model.js") and not re.fullmatch(r"/assets/[a-zA-Z0-9_.-]+\.(?:png|svg|woff2|txt|js)", path):
            return self.send_error(404)
        return super().send_head()

    def do_POST(self):
        host = self.server.host
        if (self.path != "/reference" or self.headers.get("Host") != host or
                self.headers.get("Origin") != f"http://{host}" or
                self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                return self.send_error(413)
            sites = json.loads(self.rfile.read(length))
            if not isinstance(sites, list) or not 1 <= len(sites) <= 2000:
                return self.send_error(400)
            for site in sites:
                if (not isinstance(site, list) or len(site) != 2 or any(type(v) is not int for v in site)
                        or not 1 <= site[0] <= 22 or not 1 <= site[1] <= 250000000):
                    return self.send_error(400)
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            with self.slots:
                table = self.server.train.query(sites)
        except (OSError, ValueError, subprocess.SubprocessError):
            return self.send_error(503)
        data = json.dumps({k: base64.b64encode(v).decode("ascii") for k, v in table.items()}).encode("ascii")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(repo, site, port):
    train = Train(repo)
    if not (site / "index.html").is_file():
        raise FileNotFoundError(site)
    with ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(site))) as server:
        server.host = f"127.0.0.1:{port}"
        server.train = train
        server.site = site
        print(f"http://{server.host}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=root.parent / "bga-analysis")
    parser.add_argument("--site", type=Path, default=root / "website")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve(args.repo, args.site.resolve(), args.port)

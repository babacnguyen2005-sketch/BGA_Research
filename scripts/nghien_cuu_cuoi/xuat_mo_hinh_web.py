"""Xuất hệ số CategoricalNB và thứ tự SNP cho trang phân tích ngoại tuyến."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.naive_bayes import CategoricalNB


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reference_data(repo, variants, models):
    from website_bga import Train

    train = Train(repo)
    if train.labels != models["26"]["labels"]:
        raise ValueError("Sai thứ tự quần thể")
    sites = [tuple(map(int, key.split(":")[:2])) for key in variants]
    data = train.query(sites)
    missing = set(variants) - data.keys()
    if missing:
        raise ValueError(f"Thieu {len(missing)} SNP: {sorted(missing)[:4]}")
    raw = b"".join(data[key] for key in variants)
    counts = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 26, 3)
    direct = models["26"]
    observed = counts[direct["sites"]].astype(float)
    logp = np.log(observed + 0.3) - np.log(observed.sum(axis=2,keepdims=True) + 0.9)
    return {"version": train.version, "counts": base64.b64encode(raw).decode("ascii")}, logp


def export(repo, destination):
    final = repo / "data/processed/nghien_cuu_cuoi"
    folder = final / "phan_cap"
    lock = read_json(final / "tong_hop/khoa_nghien_cuu.json")
    checkpoint = folder / "checkpoint.json"
    if digest(checkpoint) != lock["Checkpoint"]["phan_cap"]:
        raise ValueError("Checkpoint phân cấp khác bản đã khóa")
    hashes = {key.replace("\\", "/"): value for key, value in read_json(checkpoint)["SHA256"].items()}

    def verified(name):
        path = folder / name
        if digest(path) != hashes[name]:
            raise ValueError(f"Sai SHA-256 của {name}")
        return path

    chosen = read_json(verified("cau_hinh_khoa.json"))
    variants = {}
    models = {}
    weights = {}
    for key in ("5", "26", "AFR", "AMR", "EAS", "EUR", "SAS"):
        with verified(f"models/{key}.csv").open(encoding="utf-8-sig", newline="") as stream:
            ids = [row["VariantID"] for row in csv.DictReader(stream)]
        model = joblib.load(verified(f"models/{key}.joblib"))
        if not isinstance(model, CategoricalNB) or model.n_features_in_ != len(ids):
            raise ValueError(f"Mô hình {key} khác panel")
        if len(ids) != len(set(ids)) or len(ids) != chosen["K"] or len(ids) != 1000:
            raise ValueError(f"Số SNP không hợp lệ trong panel {key}")
        if not all(re.fullmatch(r"\d+:\d+:[ACGT]:[ACGT]", var) for var in ids):
            raise ValueError("Chỉ hỗ trợ SNP hai allele")
        logp = np.stack(model.feature_log_prob_, axis=0)
        if logp.shape != (len(ids), len(model.classes_), 3) or not np.isfinite(logp).all():
            raise ValueError(f"Ma trận hệ số của {key} không hợp lệ")
        # Nhiều SNP có cùng log xác suất. Dùng chỉ mục để giữ đủ độ chính xác.
        models[key] = {
            "labels": model.classes_.tolist(),
            "prior": model.class_log_prior_.tolist(),
            "sites": [variants.setdefault(var, len(variants)) for var in ids],
            "coeff": [weights.setdefault(value, len(weights)) for value in logp.ravel().tolist()],
        }
    if len({var.rsplit(":", 2)[0] for var in variants}) != len(variants):
        raise ValueError("Panel có nhiều biến thể tại cùng tọa độ")
    reference, logp = reference_data(repo, variants, models)
    expected = np.array(list(weights))[models["26"]["coeff"]]
    np.testing.assert_allclose(logp.ravel(), expected, atol=1e-10)
    payload = {
        "build": "GRCh38",
        "version": digest(checkpoint)[:12],
        "variants": list(variants),
        "logProb": list(weights),
        "models": models,
        "reference": reference,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_text("globalThis.BGA_MODEL = " + json.dumps(
        payload, separators=(",", ":"), allow_nan=False
    ) + ";\n", encoding="utf-8")
    tmp.replace(destination)
    print(f"{len(variants)} SNP, {len(models)} models, {destination.stat().st_size:,} byte")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.repo, args.out)

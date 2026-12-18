import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import CategoricalNB
from threadpoolctl import threadpool_limits


CAPS = ("5", "26", "AFR", "AMR", "EAS", "EUR", "SAS")
FOLDS = range(1, 6)
KEY = ["AIM", "Top_pct", "Cua_so_kb", "Nguong_r2", "Chien_luoc", "FS", "K"]


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.repo = a.repo.resolve()
    a.out = (a.out or a.repo / "data/processed/nghien_cuu_cuoi").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    return a.repo, a.out


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, dtype={"Cap": str, "SampleID": str}, float_precision="round_trip")


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def json_save(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def metrics(y, pred, labels):
    return dict(Accuracy=accuracy_score(y, pred), Balanced_Accuracy=balanced_accuracy_score(y, pred),
                Macro_F1=f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                Macro_Precision=precision_score(y, pred, labels=labels, average="macro", zero_division=0),
                Macro_Recall=recall_score(y, pred, labels=labels, average="macro", zero_division=0))


def model(alpha, prior):
    return CategoricalNB(alpha=alpha, fit_prior=bool(prior), min_categories=3)


def lock(folder, extra=None):
    files = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name != "checkpoint.json"}
    json_save(dict(Trang_thai="DA_KIEM_CHUNG", SHA256=files, **(extra or {})), folder / "checkpoint.json")


def verify(folder):
    cp = json_read(folder / "checkpoint.json")
    require(cp["Trang_thai"] == "DA_KIEM_CHUNG", f"Chua kiem chung {folder}")
    seen = set()
    for name, value in cp["SHA256"].items():
        key = PurePosixPath(name.replace("\\", "/"))
        require(not key.is_absolute() and key.parts and ".." not in key.parts
                and all(":" not in part for part in key.parts), f"Duong dan khong hop le {name}")
        target = folder.joinpath(*key.parts).resolve()
        require(target.is_relative_to(folder.resolve()) and key not in seen,
                f"Duong dan trung hoac ngoai checkpoint {name}")
        seen.add(key)
        require(target.is_file() and sha(target) == value, f"Sai SHA256 {name}")
    return cp

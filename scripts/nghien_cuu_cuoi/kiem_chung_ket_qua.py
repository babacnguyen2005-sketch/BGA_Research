import argparse
from pathlib import Path
from xu_ly_ket_qua import CAPS, json_read, read, require, sha, verify


def audit(repo):
    final = repo / "data/processed/nghien_cuu_cuoi"
    counts = {}
    for name in ("toi_uu", "phan_cap", "giai_thich", "danh_gia", "tong_hop"):
        cp = verify(final/name)
        counts[name] = len(cp["SHA256"])
    locked = json_read(final/"tong_hop/khoa_nghien_cuu.json")
    for name, digest in locked["Nguon"].items():
        require(sha(repo/name) == digest, f"Invalid source: {name}")
    for name, digest in locked["Checkpoint"].items():
        require(sha(final/name/"checkpoint.json") == digest, f"Invalid checkpoint: {name}")
    changes = json_read(repo/"reports/nghien_cuu_cuoi/bien_ban_bao_tri.json")["Scripts"]
    for name, digest in locked["Scripts"].items():
        rel = f"scripts/nghien_cuu_cuoi/{name}"
        if rel in changes:
            change = changes[rel]
            require(sha(repo/change["archive"]) == digest == change["original"], rel)
            require(sha(repo/rel) == change["current"], rel)
        else:
            require(sha(repo/rel) == digest, rel)
    counts["bo_sung"] = len(verify(final/"bo_sung")["SHA256"])
    manifest = read(final/"bo_sung/manifest_panel.csv")
    require(len(manifest) == 7000 and not manifest.duplicated(["Cap","VariantID"]).any(), "Invalid panel")
    for cap in CAPS:
        original = read(final/f"phan_cap/models/{cap}.csv")
        selected = manifest[manifest.Cap.eq(cap)]
        require(len(selected) == 1000 and set(selected.VariantID) == set(original.VariantID), cap)
    intervals = read(final/"bo_sung/bootstrap_CI.csv")
    require(((intervals.CI_low <= intervals.Estimate) & (intervals.Estimate <= intervals.CI_high)).all(), "Invalid bootstrap CI")
    source = repo/"data/processed/phase9/03_top_aim_ld"
    reconciliation = json_read(source/"doi_chieu_nguon.json")
    require(sha(source/"checkpoint.json") == reconciliation["Checkpoint_goc_SHA256"], "Historical checkpoint changed")
    for name, digest in reconciliation["CSV_hien_tai"].items():
        require(sha(source/name) == digest, name)
    print("Verified:", counts, "7 panels x 1000 SNP")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    audit(parser.parse_args().repo.resolve())


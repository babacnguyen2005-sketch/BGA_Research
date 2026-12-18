"""So sánh Top AIM và LD bằng điểm kiểm định chéo và các tập SNP đã lưu."""
import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd


FOLDS = (1, 2, 3, 4, 5)
CAPS = ("5", "26", "AFR", "AMR", "EAS", "EUR", "SAS")
AIMS = ("GST", "In", "MI")
K_VALUES = (50, 100, 200, 500, 1000)
FS_METHODS = ("AIM_GST", "AIM_In", "AIM_MI", "AIM_RankAvg", "AIM_NormMean",
              "ANOVA_F", "Chi2", "MAC", "Random", "DT_gini", "ANOVA_XGB_gain")
MODELS = ("NB", "KNN", "DT", "XGB")
METRICS = ["Macro_F1", "Accuracy", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall"]
ANCHOR = "ANOVA_XGB_gain"
DESIGN = ["Top_pct", "Cua_so_kb", "Nguong_r2", "Chien_luoc"]
POOL_KEY = ["Fold", "Cap", "AIM", *DESIGN]
KEY = [*POOL_KEY, "FS", "K", "Model"]
TOL = 1e-12

PROTOCOL = "data/processed/phase9/00_thiet_ke/protocol.json"
PREVIOUS = "data/processed/phase9/02_so_sanh_aim/tong_hop/"
FINGERPRINTS = {
    PROTOCOL: "d25d61b776b1f3c0acd1834162e45052bb9ed1a245241bcefdec208c5be6a401",
    PREVIOUS + "checkpoint.json": "9d898017bba6feb4a429d70a64892a9b669a74c556da064a42ceaf82ad910108",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    return pd.read_csv(path, dtype={"Cap": str}, float_precision="round_trip")


def verify_manifest(repo, manifest):
    for name, expected in manifest.items():
        resolved = (repo / name).resolve()
        require(resolved.is_relative_to(repo), f"Duong dan ngoai repo: {name}")
        require(sha(resolved) == expected, f"SHA-256 khong khop: {name}")


def verify_grid(frame, keys, expected, label):
    actual = pd.MultiIndex.from_frame(frame[keys])
    target = pd.MultiIndex.from_tuples(list(expected), names=keys)
    require(actual.is_unique, f"Trung khoa: {label}")
    require(len(actual) == len(target) and actual.difference(target).empty,
            f"Sai luoi factorial: {label}")


def load_inputs(repo):
    verify_manifest(repo, FINGERPRINTS)
    protocol = read_json(repo / PROTOCOL)
    previous = read_json(repo / (PREVIOUS + "checkpoint.json"))
    require(previous["Trang_thai"] == "DA_KIEM_CHUNG" and previous["Buoc"] == "9.3"
            and previous["Su_dung_test"] is False, "9.3 chua duoc kiem chung")
    require(protocol["Kiem_soat_leakage"]["Su_dung_Test_Phan9"] is False,
            "Sai protocol Train/CV")
    verify_manifest(repo, previous["SHA256_nguon"])
    verify_manifest(repo, previous["SHA256_dau_ra"])
    # Một script có thể đã được sửa sau khi sinh kết quả đầu vào.
    script_changes = []
    for name, expected in previous["SHA256_script"].items():
        path = repo / name
        found = sha(path) if path.exists() else None
        if found != expected:
            script_changes.append({"path": name, "expected": expected, "found": found})

    source = protocol["Bang_khong_gian_ung_vien"]
    panel_path = source["Panel"]["Duong_dan"]
    jac_path = source["Jaccard"]["Duong_dan"]
    manifest = {**FINGERPRINTS, panel_path: source["Panel"]["SHA256"],
                jac_path: source["Jaccard"]["SHA256"]}
    verify_manifest(repo, manifest)
    manifest.update(previous["SHA256_dau_ra"])
    f = protocol["Khong_gian_khao_sat"]
    designs = [(top, ld["Window_kb"], ld["r2"], strategy)
               for top, ld, strategy in product(f["Top_pct"], f["LD"], f["Chien_luoc"])]
    require(set(f["AIM"]) == set(AIMS) and set(f["Model"]) == set(MODELS),
            "Sai AIM hoac Model")
    require(set(designs) == set(product_designs()), "Sai Top/LD/Chien_luoc")

    pool = read_csv(repo / panel_path).rename(columns={"Phuong_phap": "AIM"})
    jac = read_csv(repo / jac_path).rename(columns={"Phuong_phap": "AIM"})
    expected = [(fold, cap, method, *setting)
                for fold, cap, method, setting in product(FOLDS, CAPS, AIMS, designs)]
    verify_grid(pool, POOL_KEY, expected, "SNP ung vien")
    jac_keys = ["Cap", "AIM", *DESIGN, "Fold_A", "Fold_B"]
    jac_expected = [(cap, method, *setting, a, b)
                    for cap, method, setting in product(CAPS, AIMS, designs)
                    for a, b in combinations(FOLDS, 2)]
    verify_grid(jac, jac_keys, jac_expected, "Jaccard cac cap fold")
    validate_pool(pool, jac)

    metrics = read_csv(repo / (PREVIOUS + "metrics_goc.csv"))
    prior = read_csv(repo / (PREVIOUS + "tong_hop_7_cap.csv"))
    raw_fs = [fs for fs in FS_METHODS if fs != "Random"] + ["Random_42", "Random_123", "Random_2026"]
    regimes = [*product(raw_fs, K_VALUES, ["NB"]),
               *product([ANCHOR], [500], [m for m in MODELS if m != "NB"])]
    expected = [(*setting, *regime) for setting, regime in product(expected, regimes)]
    verify_grid(metrics, KEY, expected, "metrics goc 9.3")
    require(len(metrics) == previous["So_cau_hinh_goc"] and
            np.isfinite(metrics[METRICS]).all().all() and
            metrics[METRICS].ge(0).all().all() and metrics[METRICS].le(1).all().all(),
            "Sai metrics 9.3")

    anchor = metrics.loc[metrics.Model.eq("NB") & metrics.K.eq(500) & metrics.FS.eq(ANCHOR)]
    joined = anchor.merge(pool, on=POOL_KEY, suffixes=("", "_phan7"), validate="one_to_one")
    require(len(joined) == len(pool)
            and joined.So_SNP_giu.eq(joined.So_SNP_giu_phan7).all(), "Sai so SNP 9.3 vs Phan 7")
    require(metrics.So_SNP_giu.ge(metrics.So_SNP_xep_hang).all()
            and metrics.So_SNP_xep_hang.ge(metrics.K).all(), "Sai kich thuoc panel sau FS")
    return pool, jac, metrics, prior, manifest, script_changes


def product_designs():
    for top, (kb, r2), strategy in product((0.1, 0.5, 1.0),
                                            ((100, 0.8), (500, 0.5), (500, 0.2)),
                                            ("Union", "Top_rieng")):
        yield top, kb, r2, strategy


def validate_pool(pool, jac):
    require(pool.So_SNP_giu.gt(0).all() and pool.So_SNP_giu.le(pool.So_SNP_ban_dau).all(),
            "So SNP sau LD khong hop le")
    for suffix, count in (("truoc", "So_SNP_ban_dau"), ("sau", "So_SNP_giu")):
        for side in ("A", "B"):
            cols = ["Cap", "AIM", *DESIGN, "Fold", count]
            side_pool = pool[cols].rename(columns={"Fold": f"Fold_{side}", count: side})
            jac = jac.merge(side_pool, on=cols[:-2]+[f"Fold_{side}"], validate="many_to_one")
        inter, union = jac["Giao_"+suffix], jac["Hop_"+suffix]
        # Giao và hợp phải tương thích với số lượng SNP ở hai fold.
        require(inter.ge(0).all() and union.gt(0).all() and inter.le(jac[["A","B"]].min(axis=1)).all()
                and (inter + union).eq(jac.A + jac.B).all(), f"Sai so dem Jaccard {suffix}")
        np.testing.assert_allclose(jac["Jaccard_"+suffix], inter / union, rtol=0, atol=TOL)
        jac = jac.drop(columns=["A", "B"])


def combine_random(metrics):
    result = metrics.copy()
    result["FS"] = result.FS.replace({"Random_42":"Random", "Random_123":"Random", "Random_2026":"Random"})
    grouped = result.groupby(KEY, observed=True)
    counts = grouped.size().reset_index(name="rows")
    require(counts.rows.eq(np.where(counts.FS.eq("Random"), 3, 1)).all(),
            "Thieu seed hoac trung cau hinh")
    return grouped[METRICS].mean().reset_index()


def aggregate_score(scores, prior):
    keys = ["AIM", *DESIGN, "FS", "K", "Model"]
    per_cap = scores.groupby(keys + ["Cap"], as_index=False).agg(
        Macro_F1_cap=("Macro_F1","mean"), SD_fold=("Macro_F1","std"), So_fold=("Fold","size"))
    require(per_cap.So_fold.eq(5).all(), "Thieu fold")
    overall = per_cap.groupby(keys, as_index=False).agg(
        Macro_F1_overall=("Macro_F1_cap","mean"), Macro_F1_min_cap=("Macro_F1_cap","min"),
        SD_fold_trung_binh=("SD_fold","mean"), So_cap=("Cap","size"))
    require(overall.So_cap.eq(7).all(), "Thieu cap")
    overall = overall.merge(scores.groupby(keys, as_index=False)[METRICS[1:]].mean(),
                            on=keys, validate="one_to_one")
    checked = overall.merge(prior, on=keys, suffixes=("", "_93"), validate="one_to_one")
    require(len(checked) == len(overall) == len(prior) == 3132, "Sai tong luoi 9.3")
    for field in overall.columns.difference(keys):
        np.testing.assert_allclose(checked[field], checked[field+"_93"], atol=TOL, rtol=0)
    return overall, per_cap

def describe_pools(pool, jac):
    keys = ["AIM", *DESIGN]
    sizes = pool.assign(Ty_le_giu=pool.So_SNP_giu / pool.So_SNP_ban_dau)
    sizes = sizes.groupby(keys, as_index=False).agg(
        SNP_truoc_LD_mean=("So_SNP_ban_dau", "mean"),
        SNP_sau_LD_mean=("So_SNP_giu", "mean"),
        SNP_sau_LD_min=("So_SNP_giu", "min"),
        Ty_le_giu_mean=("Ty_le_giu", "mean"))
    overlaps = jac.groupby(keys + ["Cap"], as_index=False).agg(
        Jaccard_truoc_cap=("Jaccard_truoc", "mean"),
        Jaccard_sau_cap=("Jaccard_sau", "mean"))
    stability = overlaps.groupby(keys, as_index=False).agg(
        Jaccard_truoc_mean=("Jaccard_truoc_cap", "mean"),
        Jaccard_sau_mean=("Jaccard_sau_cap", "mean"),
        Jaccard_sau_min_cap=("Jaccard_sau_cap", "min"))
    return sizes.merge(stability, on=keys, validate="one_to_one"), overlaps


def paired_effect(scores, factor, ref, candidate):
    others = [key for key in KEY if key != factor]
    if factor == "LD":
        others = [key for key in others if key not in ("Cua_so_kb", "Nguong_r2")]
    ref_rows = scores.loc[scores[factor].eq(ref), [*others, "Macro_F1"]]
    new_rows = scores.loc[scores[factor].eq(candidate), [*others, "Macro_F1"]]
    pairs = ref_rows.merge(new_rows, on=others, suffixes=("_moc", "_so_sanh"),
                           validate="one_to_one")
    require(len(pairs) == len(ref_rows) == len(new_rows) > 0, f"Thieu cap {factor}")
    return pairs.assign(Delta=pairs.Macro_F1_so_sanh-pairs.Macro_F1_moc)


def summarize_pairs(pairs, factor, ref, candidate, scope):
    by_cluster = pairs.groupby(["Fold", "Cap"]).Delta.mean()
    require(len(by_cluster) == 35, "Thieu fold-cap so sanh")
    cap = by_cluster.groupby("Cap").mean()
    fold = by_cluster.groupby("Fold").mean()
    require(len(cap) == 7 and len(fold) == 5, "Thieu cap hoac fold")
    return dict(Pham_vi=scope, Yeu_to=factor, Moc=ref, So_sanh=candidate, So_cap_ghep=len(pairs),
                Delta_Macro_F1=cap.mean(), Min_delta_cap=cap.min(), Max_delta_cap=cap.max(),
                So_cap_tang=int(cap.gt(TOL).sum()), So_fold_tang=int(fold.gt(TOL).sum()),
                Min_delta_fold=fold.min(), Max_delta_fold=fold.max(),
                So_cap_ghep_tang=int(pairs.Delta.gt(TOL).sum()),
                So_cap_ghep_hoa=int(pairs.Delta.abs().le(TOL).sum()),
                So_cap_ghep_giam=int(pairs.Delta.lt(-TOL).sum()))


def effect_tables(scores):
    scores = scores.copy()
    scores["LD"] = (scores.Cua_so_kb.astype(str) + "kb/" + scores.Nguong_r2.astype(str))
    # Gộp cửa sổ và ngưỡng thành một lựa chọn LD trước khi ghép cặp.
    # Trong so sánh yếu tố khác, giữ nguyên hai cột LD gốc.
    contrasts = {"Top_pct": [(0.1, 0.5), (0.5, 1.0), (0.1, 1.0)],
                 "LD": [("100kb/0.8","500kb/0.5"), ("500kb/0.5","500kb/0.2"),
                        ("100kb/0.8","500kb/0.2")],
                 "Chien_luoc": [("Top_rieng","Union")]}
    is_anchor = scores.FS.eq(ANCHOR) & scores.K.eq(500)
    selections = {name + "_500": scores.loc[is_anchor & scores.Model.eq(name)] for name in MODELS}
    selections["NB_11FS_5K"] = scores.loc[scores.Model.eq("NB")]
    for k in K_VALUES:
        selections[f"NB_ANOVA_{k}"] = scores.loc[
            scores.Model.eq("NB") & scores.FS.eq(ANCHOR) & scores.K.eq(k)]
    rows, by_aim, by_cap = [], [], []
    for scope, subset in selections.items():
        for factor, comparisons in contrasts.items():
            for ref, candidate in comparisons:
                comparison = paired_effect(subset, factor, ref, candidate)
                rows.append(summarize_pairs(comparison, factor, ref, candidate, scope))
                for method, part in comparison.groupby("AIM"):
                    by_aim.append(dict(AIM=method, **summarize_pairs(part, factor, ref, candidate, scope)))
                if scope == "NB_500":
                    for (method, cap), part in comparison.groupby(["AIM", "Cap"]):
                        folds = part.groupby("Fold").Delta.mean()
                        by_cap.append(dict(AIM=method, Cap=cap, Yeu_to=factor, Moc=ref,
                                           So_sanh=candidate, Delta_Macro_F1=folds.mean(),
                                           So_fold_tang=int(folds.gt(TOL).sum())))
    return pd.DataFrame(rows), pd.DataFrame(by_aim), pd.DataFrame(by_cap)


def assemble(pool, jac, raw, prior):
    scores = combine_random(raw)
    overall, per_cap = aggregate_score(scores, prior)
    costs, stability = describe_pools(pool, jac)
    design_keys = ["AIM", *DESIGN]
    result = overall.merge(costs, on=design_keys, validate="many_to_one")
    result = result.sort_values(["Model","FS","K","Macro_F1_overall"],
                                ascending=[True,True,True,False])
    anchor = result.loc[result.Model.eq("NB") & result.K.eq(500) & result.FS.eq(ANCHOR)].copy()
    require(len(anchor) == 54, "Sai so thiet ke moc")
    panel_counts = raw.loc[raw.Model.eq("NB") & raw.K.eq(500) & raw.FS.eq(ANCHOR)]
    importance = panel_counts.assign(
        Ty_le_gain_duong=panel_counts.So_SNP_importance_duong / 500,
        Co_gain_0=panel_counts.So_SNP_importance_duong.lt(500))
    importance = importance.groupby(design_keys, as_index=False).agg(
        Ty_le_gain_duong_mean=("Ty_le_gain_duong","mean"),
        So_fold_cap_co_gain_0=("Co_gain_0","sum"))
    anchor = anchor.merge(importance, on=design_keys, validate="one_to_one")
    anchor["Thieu_F1_so_voi_tot_nhat_cung_AIM"] = (
        anchor.groupby("AIM").Macro_F1_overall.transform("max") - anchor.Macro_F1_overall)
    effect, by_aim, by_cap = effect_tables(scores)
    candidates = []
    for tolerance in (0.005, 0.01, 0.02):
        eligible = anchor.loc[anchor.Thieu_F1_so_voi_tot_nhat_cung_AIM.le(tolerance + TOL)].copy()
        # Xét số SNP ứng viên trước, rồi đến Macro F1 nếu bằng nhau.
        eligible = eligible.sort_values(["AIM","SNP_sau_LD_mean","Macro_F1_overall"],
                                        ascending=[True,True,False])
        selected = eligible.drop_duplicates("AIM").copy()
        selected["Bien_giam_F1"] = tolerance
        selected["So_thiet_ke_trong_bien"] = selected.AIM.map(eligible.groupby("AIM").size())
        candidates.append(selected)
    return {
        "luoi_top_ld_7_cap": result,
        "macro_f1_theo_cap": per_cap,
        "kich_thuoc_va_jaccard_ung_vien": costs,
        "jaccard_ung_vien_theo_cap": stability,
        "moc_nb_500": anchor.sort_values("Macro_F1_overall", ascending=False),
        "chenh_lech_ghep_cap": effect,
        "chenh_lech_theo_aim": by_aim,
        "chenh_lech_theo_aim_va_cap_nb_500": by_cap,
        "ung_vien_theo_bien_giam_f1": pd.concat(candidates, ignore_index=True),
    }


def write_tables(output, results, manifest, changes):
    output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, frame in results.items():
        path = output / (name + ".csv")
        tmp = path.with_suffix(".csv.tmp")
        frame.to_csv(tmp, encoding="utf-8-sig", index=False, float_format="%.15g")
        tmp.replace(path)
        outputs[path.name] = {"rows": len(frame), "sha256": sha(path)}
    cp = {
        "Buoc": "9.4", "Trang_thai": "DA_KIEM_CHUNG",
        "CV": "Development CV cua 9.3",
        "Moc_chinh": {"FS": ANCHOR, "K": 500, "Model": "NB"},
        "Cac_fold": list(FOLDS), "Cac_cap": list(CAPS),
        "AIM": list(AIMS), "So_thiet_ke_moc": 54, "So_cau_hinh_tong_hop": 3132,
        "Doi_chieu_voi_93_atol": TOL, "Luot_fit_moi": 0, "Su_dung_Test": False,
        "Do_on_dinh": "Jaccard cua pool SNP ung vien Phan 7 truoc/sau LD, 10 cap fold moi cap",
        "SHA256_script": sha(Path(__file__)), "Script_9_3_khac_phien_ban": changes,
        "SHA256_nguon": manifest, "SHA256_dau_ra": outputs,
    }
    temp = output / "checkpoint.json.tmp"
    temp.write_text(json.dumps(cp, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(output / "checkpoint.json")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.out or repo / "data/processed/phase9/03_top_aim_ld"
    pool, jac, metrics, prior, manifest, changes = load_inputs(repo)
    print(f"Nguon hop le: {len(pool)} tap SNP, {len(jac)} cap Jaccard, {len(metrics)} dong diem",
          flush=True)
    for item in changes:
        print(f"Script nguon da sua sau khi chay: {item['path']}", flush=True)
    results = assemble(pool, jac, metrics, prior)
    outputs = write_tables(output, results, manifest, changes)
    print("Da doi chieu cac dong tong hop voi bang nguon.")
    print("Bang da luu:", {name: item["rows"] for name, item in outputs.items()})
    print("SHA256 checkpoint:", sha(output / "checkpoint.json"))


if __name__ == "__main__":
    main()

from itertools import combinations, product
from time import perf_counter
import sys

from xu_ly_ket_qua import *


def choose_candidates(repo, folder):
    source = repo / "data/processed/phase9/03_top_aim_ld"
    cp = json_read(source / "checkpoint.json")
    for name, item in cp["SHA256_dau_ra"].items():
        require(sha(source/name) == item["sha256"], "Sai bang Top AIM/LD")
    grid = read(source / "luoi_top_ld_7_cap.csv")
    nb = grid[grid.Model.eq("NB")].copy()
    save(nb, folder/"duong_cong_kich_thuoc.csv")
    pool = nb[nb.FS.eq("ANOVA_XGB_gain")]
    best = pool.sort_values("Macro_F1_overall", ascending=False).drop_duplicates(["AIM","K"])
    robust = pool[pool.K.eq(500)].sort_values("Macro_F1_min_cap", ascending=False).drop_duplicates("AIM")
    compact = read(source/"ung_vien_theo_bien_giam_f1.csv")
    compact = compact[compact.Bien_giam_F1.eq(.005)]
    chosen = pd.concat([best, robust, compact]).drop_duplicates(KEY)[KEY+["Macro_F1_overall"]]
    chosen = chosen.sort_values(KEY).reset_index(drop=True)
    chosen.insert(0,"ConfigID",[f"P{i+1:02d}" for i in range(len(chosen))])
    save(chosen, folder/"cau_hinh_khao_sat.csv")
    return chosen, read(source/"macro_f1_theo_cap.csv")


def columns_for(plan, archive, row):
    use = np.ones(len(plan), dtype=bool)
    for col in KEY:
        use &= plan[col].eq(getattr(row,col))
    require(use.sum()==1, "Khong khop cau hinh panel")
    record = plan.loc[use].iloc[0]
    pid = int(record.PanelID)
    ix = archive["cols"][archive["offsets"][pid]:archive["offsets"][pid+1]]
    require(len(ix)==row.K and np.unique(ix).size==row.K, "Sai panel")
    require(hashlib.sha256(ix.astype("<u4").tobytes()).hexdigest()==record.SHA256_panel,
            "Sai SHA panel")
    return ix


def fit_fold(core, repo, fold, cap, candidates, folder):
    fixed = folder / f"fold{fold}_{cap}.npz"
    csv = folder / f"fold{fold}_{cap}.csv"
    if fixed.exists() and csv.exists():
        return read(csv)
    base = repo / f"data/processed/phase9/02_so_sanh_aim/fold{fold}/{cap}"
    cp = json_read(base/"checkpoint_panel.json")
    for name in ("ke_hoach.csv","panels.npz"):
        path = base/name
        keys = cp["SHA256_dau_ra"]
        expected = keys.get(path.relative_to(repo).as_posix())
        require(expected is not None and sha(path)==expected, "Sai file panel "+name)
    plan = read(base/"ke_hoach.csv")
    with np.load(base/"panels.npz",allow_pickle=False) as ar:
        columns = {r.ConfigID: columns_for(plan, ar, r) for r in candidates.itertuples()}
    data = core.load_dataset(fold,cap)
    all_columns = np.unique(np.concatenate(list(columns.values())))
    train = core.load_training_matrix(data,all_columns)
    val = core.load_validation_matrix(data,all_columns)
    y, truth = data["y_train"], data["y_val"]
    labels = np.arange(len(data["Danh_sach_lop"]))
    records, panels, predictions = [], {}, {}
    for r in candidates.itertuples():
        ix = columns[r.ConfigID]
        select = np.searchsorted(all_columns,ix)
        x, v = train[:,select], val[:,select]
        panels[r.ConfigID] = data["metadata"].iloc[ix].VariantID.to_numpy(dtype=str)
        for alpha, prior in product((.1,.3,1.,3.,10.), (True,False)):
            start = perf_counter()
            clf = model(alpha,prior).fit(x,y)
            pred = clf.predict(v)
            elapsed = perf_counter()-start
            records.append(dict(ConfigID=r.ConfigID,Fold=fold,Cap=cap,Alpha=alpha,Prior=int(prior),
                                Seconds=elapsed,**metrics(truth,pred,labels)))
            predictions[f"{r.ConfigID}_{alpha}_{int(prior)}"] = pred
    # Ghi đủ dự đoán validation và danh sách SNP để đánh giá ổn định/routing.
    np.savez_compressed(fixed,**{"panel_"+k:v for k,v in panels.items()},
                        **{"pred_"+k:v for k,v in predictions.items()},
                        rows=data["dong_val"],truth=truth,labels=np.array(data["Danh_sach_lop"]))
    frame = pd.DataFrame(records)
    save(frame,csv)
    return frame


def summarize(folder, candidates, folds, source):
    data = pd.concat(folds,ignore_index=True)
    n = len(candidates)*35*10
    require(len(data)==n and not data.duplicated(["ConfigID","Fold","Cap","Alpha","Prior"]).any(),"Thieu ket qua")
    save(data, folder/"metrics_theo_fold.csv")
    keys = ["ConfigID","Alpha","Prior"]
    by_cap = data.groupby(keys+["Cap"],as_index=False).agg(
        F1=("Macro_F1","mean"),F1_std=("Macro_F1","std"),Time=("Seconds","median"))
    baseline = by_cap.query("Alpha==1 and Prior==1").merge(candidates,on="ConfigID")
    previous = source[source.Model.eq("NB")]
    merged = baseline.merge(previous,on=KEY+["Cap"],validate="one_to_one")
    require(len(merged)==len(baseline),"Thieu cap doi chieu")
    np.testing.assert_allclose(merged.F1,merged.Macro_F1_cap,atol=1e-12,rtol=0)
    save(by_cap,folder/"metrics_theo_cap.csv")
    stable = []
    for r in candidates.itertuples():
        for cap in CAPS:
            sets = []
            for f in FOLDS:
                with np.load(folder/"folds"/f"fold{f}_{cap}.npz") as z:
                    sets.append(set(z["panel_"+r.ConfigID]))
            for a,b in combinations(range(5),2):
                j = len(sets[a]&sets[b])/len(sets[a]|sets[b])
                stable.append(dict(ConfigID=r.ConfigID,Cap=cap,Fold_A=a+1,Fold_B=b+1,Jaccard=j))
    stability = pd.DataFrame(stable)
    save(stability,folder/"do_on_dinh_panel.csv")
    res = by_cap.groupby(keys,as_index=False).agg(Macro_F1=("F1","mean"),Min_cap=("F1","min"),
                                                  SD=("F1_std","mean"),Time=("Time","mean"))
    res = res.merge(stability.groupby("ConfigID",as_index=False).Jaccard.mean(),on="ConfigID").merge(candidates,on="ConfigID")
    # Pareto: tăng F1 trung bình, F1 cấp thấp nhất, Jaccard; giảm K và thời gian.
    obj = res[["Macro_F1","Min_cap","Jaccard","K","Time"]].to_numpy() * [1,1,1,-1,-1]
    res["Pareto"] = [not np.any(np.all(obj>=v,axis=1)&np.any(obj>v,axis=1)) for v in obj]
    save(res.sort_values("Macro_F1",ascending=False),folder/"pareto.csv")
    threshold = res.Macro_F1.max()-.005
    shortlist = res[res.Macro_F1.ge(threshold)].sort_values(
        ["K","Min_cap","Jaccard","Macro_F1"],ascending=[True,False,False,False])
    best=shortlist.iloc[0].to_dict()
    require(len(shortlist)>0,"Khong co cau hinh")
    # Thời gian là chỉ báo thực nghiệm, không quyết định khi sai số thời gian lớn.
    save(shortlist,folder/"cau_hinh_trong_bien.csv")
    json_save(best,folder/"cau_hinh_chon.json")
    print("Best:",best,flush=True)
    return best


def main():
    repo,out=arguments()
    folder=out/"toi_uu"
    folder.mkdir(exist_ok=True)
    if (folder/"checkpoint.json").is_file():
        verify(folder)
        print(f"Da kiem chung {folder}", flush=True)
        return
    folds_dir=folder/"folds"
    folds_dir.mkdir(exist_ok=True)
    sys.path.insert(0,str(repo/"scripts/13_toi_uu_panel"))
    import phase9_core as core
    candidates,source=choose_candidates(repo,folder)
    print(f"Da co duong cong kich thuoc va {len(candidates)} cau hinh de tuning",flush=True)
    parts=[]
    with threadpool_limits(limits=2):
        for fold,cap in product(FOLDS,CAPS):
            parts.append(fit_fold(core,repo,fold,cap,candidates,folds_dir))
            print(f"Fold {fold}, cap {cap}: {len(parts[-1])} ket qua",flush=True)
    best=summarize(folder,candidates,parts,source)
    lock(folder,dict(Su_dung_Test=False,Model="CategoricalNB",So_cau_hinh=len(candidates),
                     Lua_chon="Macro F1 trong bien 0.005, K nho, F1 cap thap nhat, Jaccard"))
    

if __name__=="__main__":
    main()

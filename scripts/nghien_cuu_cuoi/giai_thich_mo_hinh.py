import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from xu_ly_ket_qua import CAPS,FOLDS,arguments,require,read,save,verify,lock,json_read,sha


def explain(cap, path, folder):
    clf=joblib.load(path/f"{cap}.joblib")
    variants=read(path/f"{cap}.csv").VariantID.to_numpy(dtype=str)
    with np.load(path/f"{cap}_train.npz",allow_pickle=False) as z:
        x,y,ids=z["X"],z["y"],z["ids"]
    # CategoricalNB is additive in the class log joint score. Its
    # interventional Shapley values use the empirical Train marginal.
    p=np.stack([(x==g).mean(axis=0) for g in range(3)],axis=1)
    logp=np.stack(clf.feature_log_prob_,axis=1)
    expected=(logp*p[None,:,:]).sum(axis=2)
    base=clf.class_log_prior_+expected.sum(axis=1)
    all_scores=clf.predict_joint_log_proba(x)
    prediction=clf.predict(x)
    local=np.zeros(x.shape,dtype=np.float32)
    records=[]
    for c,label in enumerate(clf.classes_):
        contributions=logp[c][np.arange(x.shape[1])[None,:],x]-expected[c][None,:]
        np.testing.assert_allclose(base[c]+contributions.sum(axis=1),all_scores[:,c],rtol=1e-10,atol=1e-8)
        chosen=prediction==label
        local[chosen]=contributions[chosen]
        records.extend(dict(Cap=cap,Class=label,VariantID=v,MeanAbsSHAP=a,MeanSHAP=b)
                       for v,a,b in zip(variants,np.abs(contributions).mean(axis=0),contributions.mean(axis=0)))
    np.savez_compressed(folder/f"shap_{cap}.npz",ids=ids,variants=variants,prediction=prediction.astype(str),
                        truth=y,phi_predicted=local,base=base,classes=clf.classes_.astype(str))
    save(pd.DataFrame({"VariantID":variants,"P0":p[:,0],"P1":p[:,1],"P2":p[:,2]}),folder/f"background_{cap}.csv")
    order=np.argsort(-np.abs(local),axis=1)[:,:10]
    rows=[]
    for i, sample in enumerate(ids):
        rows.extend(dict(Cap=cap,SampleID=sample,Predicted=prediction[i],VariantID=variants[j],
                         Genotype=int(x[i,j]),SHAP=float(local[i,j])) for j in order[i])
    save(pd.DataFrame(rows),folder/f"giai_thich_ca_the_{cap}.csv")
    return pd.DataFrame(records)


def compare_scores(repo, importance, selected):
    pieces=[]
    for cap in CAPS:
        fold_scores=[]
        for fold in FOLDS:
            root=repo/f"data/processed/phase9/01_feature_selection/diem_feature_selection/fold{fold}/{cap}"
            meta=read(root/"danh_sach_snp.csv")
            fs_map=read(root/"phuong_phap_fs.csv").set_index("Phuong_phap").Dong_mang
            keep=meta.VariantID.isin(importance.loc[importance.Cap.eq(cap),"VariantID"])
            ix=meta.index[keep].to_numpy()
            a=np.load(root/"diem_fs.npy",mmap_mode="r")
            table=pd.DataFrame({"VariantID":meta.VariantID[keep],"AIM_score":a[fs_map["AIM_"+selected["AIM"]],ix],
                                "FS_score":a[fs_map[selected["FS"]],ix]})
            table=table.replace([np.inf,-np.inf],np.nan)
            fold_scores.append(table)
        mean=pd.concat(fold_scores).groupby("VariantID",as_index=False).mean()
        shap=importance[importance.Cap.eq(cap)].groupby("VariantID",as_index=False).MeanAbsSHAP.mean()
        paired=shap.merge(mean,on="VariantID",how="left")
        for metric in ("AIM_score","FS_score"):
            ok=paired[["MeanAbsSHAP",metric]].dropna()
            rho=spearmanr(ok.MeanAbsSHAP,ok[metric]).statistic if len(ok)>2 and ok[metric].nunique()>1 else np.nan
            pieces.append(dict(Cap=cap,Score=metric,Count=len(ok),Spearman=rho))
    return pd.DataFrame(pieces)


def main():
    repo,out=arguments()
    path=out/"phan_cap"
    verify(path)
    folder=out/"giai_thich"
    folder.mkdir(exist_ok=True)
    if (folder/"checkpoint.json").is_file():
        verify(folder)
        print(f"Da kiem chung {folder}", flush=True)
        return
    results=[]
    for cap in CAPS:
        results.append(explain(cap,path/"models",folder))
        print(f"SHAP {cap}: {len(results[-1])} dong",flush=True)
    importance=pd.concat(results,ignore_index=True)
    save(importance,folder/"shap_theo_lop.csv")
    top=importance.sort_values("MeanAbsSHAP",ascending=False).groupby(["Cap","Class"]).head(20)
    save(top,folder/"snp_quan_trong.csv")
    scores=compare_scores(repo,importance,json_read(path/"cau_hinh_khoa.json"))
    save(scores,folder/"doi_chieu_aim_fs.csv")
    lock(folder,dict(Su_dung_Test=False,Explainer="Exact interventional SHAP for additive log joint scores",
                     Background="Full Train empirical genotype marginal by cap",Nguon=sha(path/"checkpoint.json")))
    print(scores.to_string(index=False),flush=True)


if __name__=="__main__":
    main()

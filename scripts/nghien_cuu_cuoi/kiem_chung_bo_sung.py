import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import CategoricalNB
from threadpoolctl import threadpool_limits
from xu_ly_ket_qua import lock, verify

CAPS=("5","26","AFR","AMR","EAS","EUR","SAS")
ALPHAS=(.1,.3,1.,3.,10.)


def read(path):
    return pd.read_csv(path,dtype={"Cap":str,"SampleID":str},float_precision="round_trip")


def save(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def fit_predict(x,y,v,alpha=.3,prior=True):
    return CategoricalNB(alpha=alpha,fit_prior=bool(prior),min_categories=3).fit(x,y).predict(v)


def macro(y,pred):
    return f1_score(y,pred,labels=sorted(set(y)),average="macro",zero_division=0)


def flat_and_hier(x,cv,fold):
    valid=cv.CV_Fold.eq(fold).to_numpy()
    training=~valid
    groups=cv.Superpopulation.to_numpy()
    pop=cv.Population.to_numpy()
    flat=fit_predict(x[training],pop[training],x[valid])
    global_pred=fit_predict(x[training],groups[training],x[valid])
    local={}
    for group in CAPS[2:]:
        mask=training&(groups==group)
        local[group]=fit_predict(x[mask],pop[mask],x[valid])
    routed=np.array([local[g][j] for j,g in enumerate(global_pred)])
    return pd.DataFrame({"SampleID":cv.index[valid],"Fold":fold,"Population":pop[valid],
                         "Superpopulation":groups[valid],"Flat":flat,"Hierarchical_shared":routed,"Global_shared":global_pred})


def candidate_order(repo,data,fold,cap,chosen):
    base=repo/f"data/processed/aim_selection/panel_ung_vien/fold{fold}/{cap}"
    fs=repo/f"data/processed/phase9/01_feature_selection/diem_feature_selection/fold{fold}/{cap}"
    cfg=read(base/"cau_hinh_panel.csv")
    selected=cfg[(cfg.Phuong_phap==chosen["AIM"])&(cfg.Top_pct==chosen["Top_pct"])&
                 (cfg.Cua_so_kb==chosen["Cua_so_kb"])&(cfg.Nguong_r2==chosen["Nguong_r2"])&
                 (cfg.Chien_luoc==chosen["Chien_luoc"])]
    row=selected.iloc[0]
    assert len(selected)==1
    panel_rank=np.load(base/"thu_hang_panel.npy",mmap_mode="r")[int(row.Dong_mang),data["metadata"].Dong_ung_vien.to_numpy()]
    ranks=np.load(fs/"thu_hang_fs.npy",mmap_mode="r")
    scores=np.load(fs/"diem_fs.npy",mmap_mode="r")
    method=read(fs/"phuong_phap_fs.csv").set_index("Phuong_phap").Dong_mang
    fs_rank=ranks[int(method[chosen["FS"]])]
    allowed=np.flatnonzero((panel_rank>0)&(panel_rank<=int(row.So_SNP_giu))&(fs_rank>0))
    order=allowed[np.argsort(fs_rank[allowed])]
    return order,ranks[int(method["AIM_In"])],scores[int(method["AIM_"+chosen["AIM"]])],scores[int(method[chosen["FS"]])]


def references(repo,final,cv):
    manifest=read(repo/"data/processed/panels/manifest_ket_hop170_chinh_thuc.csv")
    wanted=set(manifest.VCF_ID)|set(manifest.VCF_ID_ngoai_panel.dropna())
    data={}
    for path in (final/"danh_gia/genotype_cache").glob("chr*.npz"):
        with np.load(path,allow_pickle=False) as z:
            ix=pd.Index(z["ids"]).get_indexer(cv.index)
            assert (ix>=0).all()
            for i,key in enumerate(z["variants"]):
                if key in wanted:
                    data[key]=z["dosage"][i,ix]
    result={}
    for name,mask in [("Gabara5",manifest.Gabara5.eq(1)),("Kidd55",manifest.Kidd55.eq(1)),
                      ("Seldin128",manifest.Seldin128.eq(1)),("Union170",np.ones(len(manifest),bool))]:
        selected=manifest[mask]
        x=np.column_stack([data[key] for key in selected.VCF_ID])
        for j,row in enumerate(selected.itertuples()):
            if pd.notna(row.VCF_ID_ngoai_panel):
                x[data[row.VCF_ID_ngoai_panel]!=0,j]=255
        result[name]=x.astype(float)
    return result,manifest


def tune_reference(x,train,val):
    x=x.copy()
    x[x==255]=np.nan
    imp=SimpleImputer(strategy="most_frequent",keep_empty_features=True).fit(x[train])
    return imp.transform(x[train]).astype(int),imp.transform(x[val]).astype(int)


def tune(rows,name,fold,cap,k,x,y,v,truth):
    for alpha,prior in product(ALPHAS,(True,False)):
        pred=fit_predict(x,y,v,alpha,prior)
        rows.append(dict(Panel=name,Fold=fold,Cap=cap,K=k,Alpha=alpha,Prior=int(prior),Macro_F1=macro(truth,pred)))


def run_cv(repo,final,out):
    sys.path.insert(0,str(repo/"scripts/13_toi_uu_panel"))
    import phase9_core as core
    cv=core.load_cv()
    chosen=json.loads((final/"toi_uu/cau_hinh_chon.json").read_text())
    ref,refs=references(repo,final,cv)
    idrs=refs.set_index("VCF_ID").rsid.to_dict()
    final_ids={cap:read(final/f"phan_cap/models/{cap}.csv") for cap in CAPS}
    saved=read(final/"phan_cap/du_doan_cv.csv")
    rows,matched,curves,annotations=[],[],[],[]
    # Fit all new comparisons on Train folds. Use the locked winning design and alpha.
    with threadpool_limits(limits=2):
        for fold,cap in product(range(1,6),CAPS):
            data=core.load_dataset(fold,cap)
            order,ranks,aim,gain=candidate_order(repo,data,fold,cap,chosen)
            vars=data["metadata"].VariantID.to_numpy()
            with np.load(final/f"toi_uu/folds/fold{fold}_{cap}.npz",allow_pickle=False) as z:
                require=set(vars[order[:1000]])==set(z["panel_"+chosen["ConfigID"]])
            assert require,(fold,cap,"Selected panel mismatch")
            train,val=data["dong_train"],data["dong_val"]
            y,truth=data["y_train"],data["y_val"]
            chosen_ids=final_ids[cap]
            index=pd.Index(vars).get_indexer(chosen_ids.VariantID)
            for variant,ix in zip(chosen_ids.VariantID,index):
                if ix>=0:
                    annotations.append(dict(Cap=cap,VariantID=variant,Fold=fold,AIM_GST=float(aim[ix]),
                                            ANOVA_XGB_gain=float(gain[ix]) if np.isfinite(gain[ix]) else np.nan))
            tests=[("K1000",1000,order[:1000])]
            for k in (1500,2000,3000):
                if len(order)>=k:
                    tests.append((f"K{k}",k,order[:k]))
                else:
                    curves.append(dict(Fold=fold,Cap=cap,Regime=f"K{k}",K=k,Eligible=len(order),Feasible=False))
            pos=order[gain[order]>0][:1000]
            if len(pos):
                tests.append(("GainPositive",len(pos),pos))
            for name,k,ix in tests:
                x=core.load_training_matrix(data,np.sort(ix))
                v=core.load_validation_matrix(data,np.sort(ix))
                score=macro(truth,fit_predict(x,y,v))
                curves.append(dict(Fold=fold,Cap=cap,Regime=name,K=k,Eligible=len(order),Feasible=True,
                                   Positive=int((gain[ix]>0).sum()),Macro_F1=score))
                if name=="K1000":
                    if cap=="26":
                        allx=core.load_selected_matrix(data,np.arange(len(cv)),np.sort(ix))
                        frame=flat_and_hier(allx,cv,fold)
                        reference=saved.set_index("SampleID").loc[frame.SampleID]
                        np.testing.assert_array_equal(frame.Flat,reference.Flat)
                        matched.append(frame)
                    tune(rows,"Panel_toi_uu",fold,cap,k,x,y,v,truth)
            ix=np.flatnonzero((ranks>0)&(ranks<=1000))
            assert len(ix)==1000
            tune(rows,"Baseline_AIM_In_cung_K",fold,cap,1000,
                 core.load_training_matrix(data,ix),y,core.load_validation_matrix(data,ix),truth)
            for name,x in ref.items():
                a,b=tune_reference(x,train,val)
                tune(rows,name,fold,cap,a.shape[1],a,y,b,truth)
            print(f"Fold {fold} {cap} completed",flush=True)
    result=pd.DataFrame(rows)
    save(result,out/"tuning_theo_fold.csv")
    by=result.groupby(["Panel","Alpha","Prior","Cap"],as_index=False).Macro_F1.mean()
    summary=by.groupby(["Panel","Alpha","Prior"],as_index=False).Macro_F1.mean()
    save(summary.sort_values(["Panel","Macro_F1"],ascending=[True,False]),out/"tuning_tong_hop.csv")
    best=summary.sort_values("Macro_F1",ascending=False).drop_duplicates("Panel")
    save(best,out/"tuning_tot_nhat.csv")
    cvmatched=pd.concat(matched,ignore_index=True)
    save(cvmatched,out/"du_doan_cv_ngan_sach_chung.csv")
    results=[]
    for fold,part in cvmatched.groupby("Fold"):
        previous=saved.set_index("SampleID").loc[part.SampleID]
        results.append(dict(Fold=fold,Flat_1000=macro(part.Population,part.Flat),
                            Hierarchical_shared_1000=macro(part.Population,part.Hierarchical_shared),
                            Hierarchical_original=macro(part.Population,previous.Hierarchical),
                            Global_shared=macro(part.Superpopulation,part.Global_shared)))
    save(results,out/"so_sanh_ngan_sach.csv")
    curve=pd.DataFrame(curves)
    save(curve,out/"kich_thuoc_va_gain_theo_fold.csv")
    group=curve.groupby("Regime",as_index=False).agg(So_fold_cap=("Feasible","sum"),
                        K_mean=("K","mean"),Macro_F1=("Macro_F1","mean"),Positive_mean=("Positive","mean"))
    save(group,out/"kich_thuoc_va_gain_tong_hop.csv")
    df=pd.DataFrame(annotations)
    agg=df.groupby(["Cap","VariantID"],as_index=False).agg(
        AIM_GST_mean=("AIM_GST","mean"),Gain_mean=("ANOVA_XGB_gain","mean"),
        Fold_score_available=("ANOVA_XGB_gain","count"),Gain_positive_folds=("ANOVA_XGB_gain",lambda x:int((x>0).sum())))
    allrows=[]
    for cap,ids in final_ids.items():
        m=ids.copy(); m.insert(0,"Cap",cap); allrows.append(m)
    full=pd.concat(allrows).merge(agg,on=["Cap","VariantID"],how="left")
    full[["CHROM","POS","REF","ALT"]]=full.VariantID.str.split(":",expand=True)
    full["GenomeBuild"]="GRCh38"
    full["rsID"]=full.VariantID.map(idrs)
    full["rsID_source"]=np.where(full.rsID.notna(),"Local reference panel manifest","Unannotated")
    save(full,out/"manifest_panel.csv")


def clustered_bootstrap(frame,group_key,truth_key,pred_keys,labels,seed=2026,B=2000):
    groups=pd.factorize(frame[group_key])[0]
    truth=pd.Categorical(frame[truth_key],categories=labels).codes.astype(np.int64)
    C=len(labels); G=int(groups.max()+1)
    matrices=[]
    for key in pred_keys:
        pred=pd.Categorical(frame[key],categories=labels).codes.astype(np.int64)
        assert (truth>=0).all() and (pred>=0).all()
        counts=np.bincount(groups*C*C+truth*C+pred,minlength=G*C*C).reshape(G,C,C)
        matrices.append(counts)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(G,np.full(G,1/G),size=B)
    samples=[]
    for counts in matrices:
        pooled=(weights@counts.reshape(G,-1)).reshape(B,C,C)
        tp=np.diagonal(pooled,axis1=1,axis2=2)
        den=pooled.sum(axis=1)+pooled.sum(axis=2)
        samples.append(np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(axis=1))
    return samples


def run_ci(repo,final,out):
    split=read(repo/"data/processed/splits/chia_train_test.csv")
    rows=[]
    for name,table in [("CV_OOF",read(final/"phan_cap/du_doan_cv.csv")),
                       ("Test_reused",read(final/"danh_gia/du_doan_test.csv").query("Panel=='Panel_toi_uu'"))]:
        f=table.merge(split[["SampleID","FamilyGroupFinal"]],on="SampleID",validate="one_to_one")
        for truth,keys in [("Superpopulation",["Global"]),("Population",["Flat","Hierarchical"])]:
            labels=sorted(f[truth].unique())
            draws=clustered_bootstrap(f,"FamilyGroupFinal",truth,keys,labels)
            def record(label,estimate,x):
                rows.append(dict(Split=name,Contrast=label,Estimate=estimate,CI_low=np.quantile(x,.025),
                                 CI_high=np.quantile(x,.975),Replicates=len(x),Family_groups=f.FamilyGroupFinal.nunique()))
            for key,x in zip(keys,draws):record(key,macro(f[truth],f[key]),x)
            if len(keys)==2:record("Hierarchical_minus_Flat",macro(f[truth],f[keys[1]])-macro(f[truth],f[keys[0]]),draws[1]-draws[0])
    save(rows,out/"bootstrap_CI.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    final=args.repo/"data/processed/nghien_cuu_cuoi"
    if (args.out/"checkpoint.json").is_file():
        verify(args.out)
    else:
        run_ci(args.repo,final,args.out)
        run_cv(args.repo,final,args.out)
        lock(args.out, {"Su_dung_Test_moi": False})

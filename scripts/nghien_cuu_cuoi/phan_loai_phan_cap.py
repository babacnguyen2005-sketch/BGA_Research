import sys
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from xu_ly_ket_qua import (CAPS,FOLDS,arguments,require,read,save,json_read,json_save,
                           metrics,model,lock,verify,sha)


def get_panel(z, config, meta):
    variants = z["panel_"+config]
    index = meta.reset_index(drop=True).reset_index().set_index("VariantID")["index"]
    require(index.index.is_unique,"Trung VariantID")
    require(set(variants).issubset(index.index),"Thieu SNP trong genotype")
    return variants,index.loc[variants].to_numpy()


def train_models(core, repo, folder, config, chosen, cv):
    target = folder/"models"
    target.mkdir(exist_ok=True)
    predictions = []
    for cap in CAPS:
        occurrences=Counter()
        matrices={}
        baseline_counts=Counter()
        baseline_matrices={}
        for f in FOLDS:
            data=core.load_dataset(f,cap)
            with np.load(repo/f"toi_uu/folds/fold{f}_{cap}.npz") as z:
                ids,ix=get_panel(z,config,data["metadata"])
            occurrences.update(ids)
            all_rows=np.arange(len(cv))
            x=core.load_selected_matrix(data,all_rows,ix)
            for j,var in enumerate(ids):
                if var in matrices:
                    require(np.array_equal(matrices[var],x[:,j]),"Genotype khac nhau giua fold")
                else:
                    matrices[var]=x[:,j].copy()
            fs=core.PHASE9/f"01_feature_selection/diem_feature_selection/fold{f}/{cap}"
            ranks=np.load(fs/"thu_hang_fs.npy",mmap_mode="r")[1]
            baseline_ix=np.sort(np.flatnonzero((ranks>0)&(ranks<=int(chosen["K"]))))
            require(len(baseline_ix)==int(chosen["K"]),"Sai baseline K")
            baseline_ids=data["metadata"].iloc[baseline_ix].VariantID.to_numpy(dtype=str)
            baseline_counts.update(baseline_ids)
            baseline_x=core.load_selected_matrix(data,all_rows,baseline_ix)
            for j,var in enumerate(baseline_ids):
                if var in baseline_matrices:
                    require(np.array_equal(baseline_matrices[var],baseline_x[:,j]),"Baseline genotype khac fold")
                else:
                    baseline_matrices[var]=baseline_x[:,j].copy()
            train_rows=data["dong_train"]
            val_rows=np.flatnonzero(cv.CV_Fold.to_numpy()==f)
            label="Superpopulation" if cap=="5" else "Population"
            m=model(chosen["Alpha"],chosen["Prior"]).fit(x[train_rows],cv.iloc[train_rows][label])
            pred=m.predict(x[val_rows])
            if cap in ("5","26"):
                use=np.ones(len(val_rows),dtype=bool)
            else:
                use=cv.iloc[val_rows].Superpopulation.eq(cap).to_numpy()
            # Khớp với dự đoán có điều kiện đã lưu cho từng panel.
            with np.load(repo/f"toi_uu/folds/fold{f}_{cap}.npz") as z:
                key=f"pred_{config}_{float(chosen['Alpha'])}_{int(chosen['Prior'])}"
                expected=z["labels"][z[key]]
                require(np.array_equal(expected,pred[use]),f"OOF khac {cap}/{f}")
            predictions.append(pd.DataFrame({"Fold":f,"Cap":cap,"SampleID":cv.index[val_rows],
                                             "Predicted":pred}))
        # Panel triển khai được chốt từ các panel độc lập trên Train:
        # ưu tiên SNP xuất hiện nhiều fold, rồi VariantID để xử lý đồng hạng.
        variants=sorted(occurrences,key=lambda s:(-occurrences[s],s))[:int(chosen["K"])]
        X=np.column_stack([matrices[v] for v in variants])
        mask=np.ones(len(cv),dtype=bool) if cap in ("5","26") else cv.Superpopulation.eq(cap).to_numpy()
        label="Superpopulation" if cap=="5" else "Population"
        y=cv[label].to_numpy()
        m=model(chosen["Alpha"],chosen["Prior"]).fit(X[mask],y[mask])
        joblib.dump(m,target/f"{cap}.joblib",compress=3)
        save(pd.DataFrame({"VariantID":variants,"FoldCount":[occurrences[s] for s in variants]}),target/f"{cap}.csv")
        np.savez_compressed(target/f"{cap}_train.npz",X=X[mask],y=y[mask].astype(str),
                            ids=cv.index[mask].to_numpy(dtype=str))
        baseline=sorted(baseline_counts,key=lambda s:(-baseline_counts[s],s))[:int(chosen["K"])]
        baseline_X=np.column_stack([baseline_matrices[v] for v in baseline])
        baseline_model=model(1.,True).fit(baseline_X[mask],y[mask])
        joblib.dump(baseline_model,target/f"baseline_{cap}.joblib",compress=3)
        save(pd.DataFrame({"VariantID":baseline,"FoldCount":[baseline_counts[v] for v in baseline]}),target/f"baseline_{cap}.csv")
        np.savez_compressed(target/f"baseline_{cap}_train.npz",X=baseline_X[mask],y=y[mask].astype(str),ids=cv.index[mask].to_numpy(dtype=str))
        print(f"{cap}: da fit 5 fold va model tren Train",flush=True)
    require(len(predictions)==35,"Can chay du 35 fold, khong co ket qua OOF cu de hop")
    return pd.concat(predictions,ignore_index=True)


def route(oof,cv):
    table=oof.pivot(index="SampleID",columns="Cap",values="Predicted").loc[cv.index]
    require(not table.isna().any().any(),"Thieu du doan local")
    local = table[list(CAPS[2:])].to_numpy()
    mapping={name:i for i,name in enumerate(CAPS[2:])}
    rows=np.arange(len(table))
    routed=local[rows,table["5"].map(mapping).to_numpy()]
    oracle=local[rows,cv.Superpopulation.map(mapping).to_numpy()]
    result=cv.reset_index()[["SampleID","CV_Fold","Population","Superpopulation"]]
    result["Global"]=table["5"].to_numpy()
    result["Flat"]=table["26"].to_numpy()
    result["Hierarchical"]=routed
    result["OracleLocal"]=oracle
    result["GlobalCorrect"]=result.Global.eq(result.Superpopulation)
    result["HierCorrect"]=result.Hierarchical.eq(result.Population)
    require(not ((~result.GlobalCorrect)&result.HierCorrect).any(),"Routing sai")
    return result,table


def assess(result,table,folder):
    scores=[]
    for f,part in result.groupby("CV_Fold"):
        for key,truth in [("Global","Superpopulation"),("Flat","Population"),
                          ("Hierarchical","Population"),("OracleLocal","Population")]:
            scores.append(dict(Fold=f,Model=key,**metrics(part[truth],part[key],sorted(part[truth].unique()))))
        for cap in CAPS[2:]:
            sub=part[part.Superpopulation.eq(cap)]
            scores.append(dict(Fold=f,Model=cap,**metrics(sub.Population,table.loc[sub.SampleID,cap],
                                                                sorted(sub.Population.unique()))))
    save(pd.DataFrame(scores),folder/"metrics_cv.csv")
    save(pd.DataFrame(scores).drop(columns="Fold").groupby("Model",as_index=False).mean(),folder/"tong_hop_cv.csv")
    save(result,folder/"du_doan_cv.csv")
    errors=result.assign(RoutingError=~result.GlobalCorrect,LocalError=result.GlobalCorrect&~result.HierCorrect)
    save(errors.groupby("Superpopulation",as_index=False).agg(
        Samples=("SampleID","size"),RoutingError=("RoutingError","sum"),LocalError=("LocalError","sum"),
        Correct=("HierCorrect","sum")),folder/"loi_routing.csv")
    for key,truth in [("Global","Superpopulation"),("Flat","Population"),("Hierarchical","Population")]:
        save(pd.crosstab(result[truth],result[key]).reset_index(),folder/f"confusion_{key}.csv")


def main():
    repo,out=arguments()
    cp=verify(out/"toi_uu")
    folder=out/"phan_cap"
    folder.mkdir(exist_ok=True)
    if (folder/"checkpoint.json").exists():
        verify(folder)
        return
    sys.path.insert(0,str(repo/"scripts/13_toi_uu_panel"))
    import phase9_core as core
    cv=core.load_cv()
    chosen=json_read(out/"toi_uu/cau_hinh_chon.json")
    with threadpool_limits(limits=2):
        oof=train_models(core,out,folder,chosen["ConfigID"],chosen,cv)
    result,table=route(oof,cv)
    assess(result,table,folder)
    json_save(chosen,folder/"cau_hinh_khoa.json")
    lock(folder,dict(Su_dung_Test=False,Panel_cuoi="Dong thuan cac panel Train-fold",
                     Luu_y="CV danh gia panel cua tung fold; panel trien khai dong thuan tren toan Train",
                     Nguon_toi_uu=sha(out/"toi_uu/checkpoint.json")))
    print(read(folder/"tong_hop_cv.csv").to_string(index=False),flush=True)


if __name__=="__main__":
    main()

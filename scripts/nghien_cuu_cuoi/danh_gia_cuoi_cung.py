import os
import re
import subprocess
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from xu_ly_ket_qua import (CAPS,arguments,require,read,save,verify,lock,json_read,sha,
                           metrics,model)


def extract(repo, folder, requested, ids, aliases):
    exe=os.environ.get("BCFTOOLS",r"C:\msys64\ucrt64\bin\bcftools.exe")
    ids=list(ids)
    wanted=set(requested)
    samples=folder/"samples.txt"
    samples.write_text("\n".join(ids)+"\n",encoding="utf-8")
    features={}
    for chrom in range(1,23):
        sites={v for v in wanted if v.split(":")[0]==str(chrom)}
        if not sites:
            continue
        raw=list((repo/"data/raw").glob(f"*chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"))
        require(len(raw)==1,f"Thieu VCF chr{chrom}")
        regions=folder/f"chr{chrom}_regions.txt"
        positions=sorted({aliases.get(v,int(v.split(":")[1])) for v in sites})
        regions.write_text("".join(f"chr{chrom}\t{pos}\t{pos}\n" for pos in positions),encoding="utf-8")
        cache=folder/f"chr{chrom}.npz"
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                require(set(z["variants"])==sites and np.array_equal(z["ids"],ids),"Cache sai")
                features.update(zip(z["variants"],z["dosage"]))
            continue
        cmd=[exe,"query","--regions-overlap","0","-R",str(regions),"-S",str(samples),
             "-f",r"%CHROM\t%POS\t%ID\t%REF\t%ALT[\t%SAMPLE=%GT]\n",str(raw[0])]
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8")
        found={}
        # Query records are consumed line by line, without retaining VCF text.
        for line in proc.stdout:
            fields=line.rstrip("\r\n").split("\t")
            ch,pos,vid,ref,alts=fields[:5]
            for j,alt in enumerate(alts.split(","),1):
                key=f"{ch.removeprefix('chr')}:{pos}:{ref}:{alt}"
                if vid in aliases and vid in sites:
                    require(aliases[vid]==int(pos) and vid.split(":")[0]==ch.removeprefix("chr")
                            and vid.split(":")[2:]==[ref,alt],"Sai record allele ngoai panel")
                    key=vid
                if key not in sites:
                    continue
                require(key not in found,f"Trung allele {key}")
                entries=dict(field.split("=",1) for field in fields[5:])
                require(set(entries)==set(ids),"Sai sample VCF")
                dosage=np.full(len(ids),255,dtype=np.uint8)
                for i, sid in enumerate(ids):
                    alleles=re.split(r"[/|]",entries[sid])
                    if len(alleles)==2 and all(a in ("0",str(j)) for a in alleles):
                        dosage[i]=alleles.count(str(j))
                found[key]=dosage
        stderr=proc.stderr.read()
        code=proc.wait()
        require(code==0,f"bcftools chr{chrom}: {stderr}")
        require(set(found)==sites,f"Thieu {len(sites-set(found))} SNP chr{chrom}")
        ordered=sorted(sites)
        np.savez_compressed(cache,variants=np.array(ordered),ids=np.array(ids),dosage=np.stack([found[v] for v in ordered]))
        features.update(found)
        print(f"chr{chrom}: {len(found)} SNP",flush=True)
    require(set(features)==wanted,"Thieu SNP")
    return features


def get_matrix(features,variants):
    return np.column_stack([features[v] for v in variants])


def predict_missing(clf, x):
    valid=x<=2
    if valid.all():
        return clf.predict(x)
    safe=np.where(valid,x,0)
    logp=np.stack(clf.feature_log_prob_,axis=1)
    scores=np.empty((len(x),len(clf.classes_)))
    for c in range(len(clf.classes_)):
        terms=logp[c][np.arange(x.shape[1])[None,:],safe]
        scores[:,c]=clf.class_log_prior_[c]+np.where(valid,terms,0.).sum(axis=1)
    return clf.classes_[scores.argmax(axis=1)]


def score_rows(result, truth, pred, cap, name, kind, k):
    row=dict(Cap=cap,Panel=name,Model=kind,SNP=k,Count=len(truth),
             **metrics(truth,pred,sorted(set(truth))))
    result.append(row)


def route(preds, subset):
    groups=preds["5"]
    return np.array([preds[group][i] for i,group in enumerate(groups)])


def assess_models(repo, out, folder, features, split, models):
    mask_train=split.Tap.eq("Train").to_numpy()
    mask_test=split.Tap.eq("Test").to_numpy()
    train,test=split[mask_train],split[mask_test]
    rows, predictions=[],[]
    for prefix,name in [("","Panel_toi_uu"),("baseline_","Baseline_AIM_In_cung_K")]:
        preds={}
        for cap in CAPS:
            path=models/f"{prefix}{cap}"
            panel=read(path.with_suffix(".csv")).VariantID.tolist()
            x=get_matrix(features,panel)
            label="Superpopulation" if cap=="5" else "Population"
            mask=mask_train if cap in ("5","26") else mask_train&split.Superpopulation.eq(cap).to_numpy()
            with np.load(models/f"{prefix}{cap}_train.npz",allow_pickle=False) as store:
                by_id={sid:i for i,sid in enumerate(split.SampleID)}
                order=[by_id[sid] for sid in store["ids"]]
                require(set(order)==set(np.flatnonzero(mask)),"Sai tap Train")
                np.testing.assert_array_equal(x[order],store["X"])
            missing=int((x[mask_test]>2).sum())
            clf=joblib.load(path.with_suffix(".joblib"))
            pred=predict_missing(clf,x[mask_test])
            preds[cap]=pred
            use=np.ones(len(test),dtype=bool) if cap in ("5","26") else test.Superpopulation.eq(cap).to_numpy()
            score_rows(rows,test.loc[use,label],pred[use],cap,name,"NB",len(panel))
            rows[-1]["Missing_GT_Test"]=missing
            save(pd.crosstab(test.loc[use,label],pred[use]).reset_index(),
                 folder/f"confusion_{name}_cap_{cap}.csv")
        hierarchical=route(preds,test)
        score_rows(rows,test.Population,hierarchical,"Hierarchical26",name,"NB",len(set(
            v for cap in ("5",*CAPS[2:]) for v in read(models/f"{prefix}{cap}.csv").VariantID)))
        prediction=test[["SampleID","Population","Superpopulation"]].copy()
        prediction["Panel"]=name
        prediction["Global"]=preds["5"]
        prediction["Flat"]=preds["26"]
        prediction["Hierarchical"]=hierarchical
        predictions.append(prediction)
    manifest=read(repo/"data/processed/panels/manifest_ket_hop170_chinh_thuc.csv")
    for name,selection in [("Gabara5",manifest.Gabara5.eq(1)),("Kidd55",manifest.Kidd55.eq(1)),
                           ("Seldin128",manifest.Seldin128.eq(1)),("Union170",np.ones(len(manifest),bool))]:
        selected=manifest[selection]
        x=get_matrix(features,selected.VCF_ID)
        for j,row in enumerate(selected.itertuples()):
            if pd.notna(row.VCF_ID_ngoai_panel):
                other=features[row.VCF_ID_ngoai_panel]
                x[(other!=0),j]=255
        preds={}
        for cap in CAPS:
            label="Superpopulation" if cap=="5" else "Population"
            mask=mask_train if cap in ("5","26") else mask_train&split.Superpopulation.eq(cap).to_numpy()
            tr=x[mask].astype(float)
            te=x[mask_test].astype(float)
            tr[tr==255]=np.nan
            te[te==255]=np.nan
            imp=SimpleImputer(strategy="most_frequent",keep_empty_features=True).fit(tr)
            train_x=imp.transform(tr).astype(int)
            test_x=imp.transform(te).astype(int)
            clf=model(1.,True).fit(train_x,split.loc[mask,label])
            pred=clf.predict(test_x)
            preds[cap]=pred
            use=np.ones(len(test),dtype=bool) if cap in ("5","26") else test.Superpopulation.eq(cap).to_numpy()
            score_rows(rows,test.loc[use,label],pred[use],cap,name,"NB",len(selected))
        h=route(preds,test)
        score_rows(rows,test.Population,h,"Hierarchical26",name,"NB",len(selected))
    save(pd.DataFrame(rows),folder/"metrics_test.csv")
    combined=pd.concat(predictions,ignore_index=True)
    save(combined,folder/"du_doan_test.csv")
    for name, part in combined.groupby("Panel"):
        for key,truth in [("Global","Superpopulation"),("Flat","Population"),("Hierarchical","Population")]:
            save(pd.crosstab(part[truth],part[key]).reset_index(),folder/f"confusion_{name}_{key}.csv")


def main():
    repo,out=arguments()
    a=verify(out/"toi_uu")
    b=verify(out/"phan_cap")
    c=verify(out/"giai_thich")
    folder=out/"danh_gia"
    folder.mkdir(exist_ok=True)
    if (folder/"checkpoint.json").exists():
        verify(folder)
        return
    models=out/"phan_cap/models"
    split=read(repo/"data/processed/splits/chia_train_test.csv")
    require(split.SampleID.is_unique and split.Tap.value_counts().to_dict()=={"Train":2561,"Test":641},"Sai split")
    require(split.groupby("FamilyGroupFinal").Tap.nunique().max()==1,"Ro ri gia dinh")
    manifest=read(repo/"data/processed/panels/manifest_ket_hop170_chinh_thuc.csv")
    wanted=set(manifest.VCF_ID)|set(manifest.VCF_ID_ngoai_panel.dropna())
    for cap in CAPS:
        for prefix in ("","baseline_"):
            wanted.update(read(models/f"{prefix}{cap}.csv").VariantID)
    extraction=folder/"genotype_cache"
    extraction.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        aliases={row.VCF_ID_ngoai_panel:int(row.POS) for row in manifest.itertuples() if pd.notna(row.VCF_ID_ngoai_panel)}
        features=extract(repo,extraction,wanted,split.SampleID,aliases)
        assess_models(repo,out,folder,features,split,models)
    baseline=read(repo/"data/processed/phase9/00_thiet_ke/baseline_reference_panels.csv")
    save(baseline,folder/"baseline_cv.csv")
    lock(folder,dict(Test_exposure="641 mau da tung duoc danh gia trong lan chay cu 2 cap",
                    So_mau_test=641,So_mau_train=2561,So_SNP_trich_xuat=len(wanted),
                    Nguon_khoa={k:sha(out/k/"checkpoint.json") for k in ("toi_uu","phan_cap","giai_thich")}))
    print(read(folder/"metrics_test.csv").to_string(index=False),flush=True)


if __name__=="__main__":
    main()

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from xu_ly_ket_qua import arguments,read,verify,json_read,json_save,save,lock,sha


def report(repo,out):
    opt=out/"toi_uu"
    hier=out/"phan_cap"
    explain=out/"giai_thich"
    test=out/"danh_gia"
    for path in (opt,hier,explain,test):
        verify(path)
    dest=out/"tong_hop"
    dest.mkdir(exist_ok=True)
    if (dest/"checkpoint.json").is_file():
        verify(dest)
        print(f"Da kiem chung {dest}", flush=True)
        return
    chosen=json_read(opt/"cau_hinh_chon.json")
    pareto=read(opt/"pareto.csv")
    cv=read(hier/"tong_hop_cv.csv")
    test_metrics=read(test/"metrics_test.csv")
    kcurve=read(opt/"duong_cong_kich_thuoc.csv")
    curve=kcurve[kcurve.FS.eq("ANOVA_XGB_gain")].groupby(["AIM","K"],as_index=False).Macro_F1_overall.max()
    fig,ax=plt.subplots(figsize=(7,4.3),layout="constrained")
    for aim,g in curve.groupby("AIM"):
        ax.plot(g.K,g.Macro_F1_overall,marker="o",label=aim)
    ax.set(xlabel="Number of SNPs",ylabel="Development CV macro F1",xscale="log",
           title="Panel size and ancestry classification")
    ax.set_xticks([50,100,200,500,1000],labels=["50","100","200","500","1000"])
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(dest/"kich_thuoc_panel.png",dpi=180)
    plt.close(fig)
    focus=test_metrics[test_metrics.Cap.isin(["5","26","Hierarchical26"])]
    order=["5","26","Hierarchical26"]
    pivot=focus.pivot(index="Panel",columns="Cap",values="Macro_F1")[order]
    pivot=pivot.reindex(["Panel_toi_uu","Baseline_AIM_In_cung_K","Gabara5","Kidd55","Seldin128","Union170"])
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    pivot.plot.bar(ax=ax,rot=15)
    ax.set(ylabel="Macro F1",xlabel="",ylim=(0,1),title="Test results on 641 ancestry-reference samples")
    ax.legend(title="Classification")
    ax.grid(axis="y",alpha=.2)
    fig.savefig(dest/"so_sanh_test.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    for ax,key in zip(axes,("Flat","Hierarchical")):
        matrix=read(test/f"confusion_Panel_toi_uu_{key}.csv").set_index("Population")
        # Row-normalized confusion matrix, shared color scale.
        matrix=matrix.reindex(index=sorted(matrix.index),columns=sorted(matrix.index),fill_value=0)
        fraction=matrix.div(matrix.sum(axis=1),axis=0)
        im=ax.imshow(fraction,cmap="Blues",vmin=0,vmax=1)
        ax.set_xticks(range(len(matrix)),matrix.columns,rotation=90,fontsize=7)
        ax.set_yticks(range(len(matrix)),matrix.index,fontsize=7)
        ax.set(title=key,xlabel="Predicted",ylabel="True population")
    fig.colorbar(im,ax=axes,label="Fraction of true population",shrink=.75)
    fig.savefig(dest/"confusion_flat_va_hierarchical.png",dpi=200)
    plt.close(fig)
    rout=read(hier/"loi_routing.csv")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    rout.set_index("Superpopulation")[["Correct","RoutingError","LocalError"]].plot.bar(stacked=True,ax=ax,rot=0)
    ax.set(xlabel="Superpopulation",ylabel="OOF individuals",title="Hierarchical prediction and error propagation")
    ax.legend(frameon=False)
    fig.savefig(dest/"loi_phan_cap.png",dpi=180)
    plt.close(fig)
    def markdown(table,columns):
        values=table[columns].copy()
        for col in columns:
            if pd.api.types.is_float_dtype(values[col]):
                values[col]=values[col].map(lambda x:f"{x:.6f}")
        return "| "+" | ".join(columns)+" |\n| "+" | ".join(["---"]*len(columns))+" |\n"+ "\n".join("| "+" | ".join(map(str,r))+" |" for r in values.itertuples(index=False,name=None))
    text=f"""# Báo cáo tổng hợp nghiên cứu

## Phương pháp và phạm vi

Tối ưu kích thước trên 54 cách dựng pool, 11 phương pháp FS và 5 kích thước bằng Naive Bayes. KNN, DT và XGB đã đối chiếu ở mốc 500 SNP của lần chạy đã lưu. Chọn 21 cấu hình ANOVA_XGB_gain để khảo sát alpha và prior của CategoricalNB. Tất cả chọn cấu hình bằng development CV trên Train 2.561 mẫu và 7 cấp, theo nhóm gia đình. Phép thử độ ổn định dùng Jaccard giữa 10 cặp fold. Pareto xét F1 chung, F1 thấp nhất theo cấp, Jaccard, K và thời gian. Quy tắc xác định điểm cuối ưu tiên K nhỏ trong biên 0,005 F1, sau đó F1 cấp thấp nhất và Jaccard.

Cấu hình được chọn: {chosen['AIM']}, Top {chosen['Top_pct']}%, LD {chosen['Cua_so_kb']} kb / {chosen['Nguong_r2']}, {chosen['Chien_luoc']}, {chosen['FS']}, K={chosen['K']}, alpha={chosen['Alpha']}, prior theo tần suất={bool(chosen['Prior'])}. Macro F1 development CV đạt {chosen['Macro_F1']:.6f}, thấp nhất theo cấp {chosen['Min_cap']:.6f}, Jaccard {chosen['Jaccard']:.6f}. Số cấu hình Pareto: {int(pareto.Pareto.sum())}.

## Phân loại phân cấp

Global 5 định tuyến đến một trong 5 mô hình local. Khi đánh giá CV, từng mô hình được fit trên Training fold. Các mô hình local dự đoán tất cả validation rồi chọn kết quả theo Global dự đoán. OracleLocal sử dụng nhãn superpopulation thật để định lượng lỗi định tuyến. Panel triển khai dùng SNP đồng thuận giữa các fold, ưu tiên tần suất xuất hiện rồi VariantID, sau đó huấn luyện trên toàn Train. CV mô tả quy trình với panel riêng từng fold, không phải đánh giá độc lập của panel đồng thuận.

{markdown(cv,['Model','Accuracy','Macro_F1','Balanced_Accuracy'])}

## Giải thích SHAP

Mỗi điểm là giá trị Shapley interventional chính xác của log joint score theo lớp của CategoricalNB. Dùng phân bố genotype Train thực nghiệm làm nền. Đã kiểm tra tổng các phi cộng với giá trị nền tái tạo log joint score. Giá trị giải thích theo lớp và từng cá thể được lưu, đồng thời đối chiếu tương quan Spearman với AIM và FS. Kết quả thuộc mô hình cộng log score, không chuyển trực tiếp thành đóng góp vào xác suất posterior.

## Đánh giá cuối

Tập Test gồm 641 mẫu. Có ghi nhận các mẫu này từng được đánh giá trong lần chạy cũ theo hai cấp. Kết quả hiện tại do đó là đánh giá trên tập Test đã từng được sử dụng, và cần dữ liệu độc lập mới để kiểm chứng khách quan hơn. Các quyết định chọn panel và siêu tham số hiện tại dùng Train/CV. Genotype panel triển khai được đối chiếu với genotype Train trước khi đánh giá.

{markdown(focus,['Cap','Panel','SNP','Accuracy','Macro_F1','Balanced_Accuracy'])}

Kết quả baseline AIM_In dùng cùng K, chọn đồng thuận theo fold và Naive Bayes với alpha=1. Panel tham chiếu dùng imputation mode học từ Train riêng từng cấp. Có bảng baseline CV đầy đủ của nghiên cứu trước để đối chiếu.

## Tài liệu tái lập

Các checkpoint lưu mã SHA-256 cho đầu ra. Mã nguồn dùng các tập dữ liệu do pipeline trước chuẩn bị. Kết quả có định danh cá thể, genotype, fitted models và cache chỉ lưu cục bộ. Thư mục GitHub chứa mã, panel và bảng tổng hợp.
"""
    (dest/"bao_cao_tong_hop.md").write_text(text,encoding="utf-8")
    sources=[
        "data/processed/splits/khoa_thiet_ke_thuc_nghiem.json",
        "data/processed/aim_selection/khoa_aim_selection.json",
        "data/processed/ml_benchmark/khoa_ml_benchmark.json",
        "data/processed/phase9/00_thiet_ke/protocol.json",
        "data/processed/phase9/01_feature_selection/kiem_tra_feature_importance/checkpoint.json",
        "data/processed/phase9/02_so_sanh_aim/tong_hop/checkpoint.json",
        "data/processed/phase9/03_top_aim_ld/checkpoint.json"]
    scripts=["xu_ly_ket_qua.py","toi_uu_panel.py","phan_loai_phan_cap.py",
             "giai_thich_mo_hinh.py","danh_gia_cuoi_cung.py","tong_hop_nghien_cuu.py"]
    json_save(dict(Trang_thai="DA_KHOA_KET_QUA",
                   Nguon={name:sha(repo/name) for name in sources},
                   Checkpoint={p.name:sha(p/"checkpoint.json") for p in (opt,hier,explain,test)},
                   Scripts={name:sha(Path(__file__).parent/name) for name in scripts},
                   Test_exposure="641 samples evaluated previously under old two-cap design"),
              dest/"khoa_nghien_cuu.json")
    lock(dest)
    print(dest,flush=True)


if __name__=="__main__":
    repo,out=arguments()
    report(repo,out)

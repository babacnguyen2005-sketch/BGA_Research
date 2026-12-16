
"""
Tong hop ket qua Pilot Study cua Phan 7 - AIM Selection.

1. Do tuong dong giua cac tap SNP

    J(A, B) = |A giao B| / |A hop B|

    Retention = |A giao B| / |A| * 100

Trong do:
    A, B: hai tap SNP can so sanh.
    J: he so Jaccard.
    Retention: ty le SNP cua tap A duoc giu lai.

2. Tuong quan thu hang Spearman

    rho = Corr(Rank(X), Rank(Y))

Trong do:
    X, Y: hai vector diem AIM.
    Rank: thu hang, su dung average rank khi dong diem.
    Corr: he so tuong quan Pearson cua hai vector thu hang.

3. Do nhay AIM theo gia dinh

    Delta_mean = Mean_dai_dien - Mean_day_du

    Delta_pct = Delta_mean / Mean_day_du * 100

    MAE = sum(|x_i - y_i|) / N

Trong do:
    x_i: diem AIM cua SNP i tren toan bo training.
    y_i: diem AIM cua SNP i tren mau dai dien gia dinh.
    N: so SNP duoc so sanh.

4. Linkage Disequilibrium

    r2 = Cov(X, Y)^2 / (Var(X) * Var(Y))

Trong do:
    X, Y: vector genotype dosage cua hai SNP.
    r2: muc do tuong quan binh phuong giua hai SNP.

    Neu phuong sai bang 0 thi r2 khong xac dinh.
    Khong thay gia tri khong xac dinh bang 0.

5. Ty le giam so phep tinh LD

    Giam_so_cap_pct = (1 - N_truc_tiep / N_day_du) * 100

Trong do:
    N_day_du: so cap SNP duoc tinh theo cach day du.
    N_truc_tiep: so cap SNP duoc tinh boi greedy truc tiep.

6. Kiem tra MAC local

    N_SNP = N_MAC_0 + N_MAC_1_4 + N_MAC_ge_5

    MAC_1_4_pct = N_MAC_1_4 / N_SNP * 100

7. Phuong phap va gia dinh

    - Chi tong hop Pilot Study tren NST 22, fold 1.
    - Kiem tra so dong va tinh hop le cua cac bang.
    - Doi chieu SHA256 voi checkpoint hien co.
    - Tinh lai cac thong ke co the kiem tra tu bang tong hop.
    - Giu nguyen cac bang CSV nguon.
    - Cho phep NaN trong bang r2 cua ba SNP khao sat.
    - Khong tinh lai diem AIM tu genotype.
    - Khong chay lai LD pruning.
    - Khong sao chep danh sach SampleID hay genotype.
    - Khong su dung tap Test.
    - Khong chon cau hinh AIM, LD hoac model toi uu.
    - Ket qua pilot khong dai dien cho toan bo genome.
"""

from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd


goc = Path(__file__).resolve().parents[1]

nguon = goc / "data/processed/aim_selection"

source_code = (
    goc.parent
    / "BGA_GitHub"
    / "03_Code"
    / "Source_Code"
)

ket_qua = (
    source_code
    / "Results"
    / "07_AIM_Selection"
    / "Pilot_Study"
)

thu_muc_script = source_code / "Source files/scripts"


def kiem_tra(dieu_kien, thong_bao):

    if not dieu_kien:
        raise ValueError(thong_bao)


def tinh_sha256(file):

    with file.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def doc_json(file):

    with file.open(encoding="utf-8-sig") as f:
        return json.load(f)


def kiem_tra_gan_bang(a, b, ten, atol=2e-6):

    kiem_tra(
        np.allclose(a, b, atol=atol, rtol=0),
        f"Sai gia tri: {ten}"
    )


# 1. Kiem tra checkpoint

kiem_tra(
    source_code.is_dir(),
    "Khong tim thay Source_Code"
)

file_cp_aim = (
    nguon
    / "so_sanh/chr22_fold1_checkpoint.json"
)

file_cp_gia_dinh = (
    nguon
    / "theo_gia_dinh/chr22_fold1/so_sanh_checkpoint.json"
)

cp_aim = doc_json(file_cp_aim)

cp_gia_dinh = doc_json(file_cp_gia_dinh)

for cp in [cp_aim, cp_gia_dinh]:

    kiem_tra(
        cp["NST"] == 22
        and cp["Fold"] == 1
        and cp["So_SNP"] == 419156,
        "Sai pham vi Pilot Study"
    )

    kiem_tra(
        cp["Ty_le_top"] == [0.1, 0.5, 1, 2, 5, 10],
        "Sai ty le Top AIM"
    )

    kiem_tra(
        cp["Dong_diem"] == "Giu_toan_bo_tai_ranh_gioi",
        "Sai quy tac dong diem"
    )

kiem_tra(
    cp_aim["Phuong_phap"] == ["GST", "In", "MI"]
    and cp_aim["So_nhom"] == [5, 26]
    and cp_aim["Ap_dung_bo_loc"] is False,
    "Sai cau hinh so sanh AIM"
)

kiem_tra(
    cp_gia_dinh["So_ca_the_training"] == 2049
    and cp_gia_dinh["So_ca_the_dai_dien"] == 1186
    and cp_gia_dinh["Loc_lai_MAC"] is False,
    "Sai cau hinh AIM theo gia dinh"
)

sha_dau_ra = {
    **cp_aim["SHA256_dau_ra"],
    **cp_gia_dinh["SHA256_dau_ra"]
}

kiem_tra(
    len(sha_dau_ra) == 8,
    "Sai so file SHA256 dau ra"
)

for duong_dan, sha in sha_dau_ra.items():

    kiem_tra(
        tinh_sha256(goc / duong_dan) == sha,
        f"SHA256 khong khop: {duong_dan}"
    )


# 2. Danh sach bang nguon

danh_sach_file = []

cac_nhom = [
    (
        "so_sanh",
        "01_So_sanh_diem_AIM",
        {
            "chr22_fold1_jaccard.csv": 36,
            "chr22_fold1_ket_hop.csv": 12,
            "chr22_fold1_nguong_top.csv": 36,
            "chr22_fold1_phan_vi.csv": 9,
            "chr22_fold1_spearman.csv": 6
        }
    ),
    (
        "theo_gia_dinh/chr22_fold1",
        "02_AIM_theo_gia_dinh",
        {
            "phan_bo_mau_dai_dien.csv": 26,
            "so_sanh_diem.csv": 6,
            "so_sanh_theo_mac.csv": 18,
            "so_sanh_top.csv": 36
        }
    ),
    (
        "ld/chr22_fold1_v2",
        "03_Khao_sat_LD",
        {
            "khao_sat_luoi_ld.csv": 9,
            "ld_ba_snp_khao_sat.csv": 3,
            "so_sanh_chien_luoc_ld.csv": 27,
            "so_sanh_ld_sieu_population.csv": 5
        }
    ),
    (
        "ld/chr22_fold1_v2/greedy_truc_tiep",
        "03_Khao_sat_LD",
        {
            "so_sanh_greedy.csv": 27
        }
    ),
    (
        "ld_local/chr22_fold1",
        "04_LD_local",
        {
            "khao_sat_mac_local.csv": 5,
            "so_sanh_greedy_local.csv": 45
        }
    )
]

for tm_nguon, tm_dich, cac_file in cac_nhom:

    for ten, so_dong in cac_file.items():

        danh_sach_file.append((
            nguon / tm_nguon / ten,
            tm_dich,
            so_dong
        ))


# 3. Doc va kiem tra bang nguon

cac_bang = {}

cot_khong_cong_bo = {
    "sampleid",
    "sample_id",
    "iid",
    "fid",
    "fatherid",
    "motherid",
    "familyid",
    "familygroup",
    "familygroupfinal"
}

for file, tm_dich, so_dong in danh_sach_file:

    df = pd.read_csv(file)

    kiem_tra(
        len(df) == so_dong,
        f"Sai so dong: {file.name}"
    )

    kiem_tra(
        not df.duplicated().any(),
        f"Trung dong: {file.name}"
    )

    kiem_tra(
        not (
            set(df.columns.str.lower())
            & cot_khong_cong_bo
        ),
        f"Co cot thong tin ca the: {file.name}"
    )

    if file.name != "ld_ba_snp_khao_sat.csv":

        kiem_tra(
            not df.isna().any().any(),
            f"Co gia tri thieu: {file.name}"
        )

    cac_bang[file.name] = df

kiem_tra(
    len(cac_bang) == 16,
    "Sai so bang Pilot Study"
)

tong_so_dong = sum(
    len(df) for df in cac_bang.values()
)

kiem_tra(
    tong_so_dong == 306,
    "Sai tong so dong Pilot Study"
)


# 4. Kiem tra Jaccard

for ten in [
    "chr22_fold1_jaccard.csv",
    "so_sanh_top.csv",
    "so_sanh_chien_luoc_ld.csv"
]:

    df = cac_bang[ten]

    kiem_tra(
        (df["Giao"] >= 0).all()
        and (df["Hop"] > 0).all()
        and (df["Giao"] <= df["Hop"]).all(),
        f"Sai giao va hop: {ten}"
    )

    kiem_tra_gan_bang(
        df["Jaccard"],
        df["Giao"] / df["Hop"],
        f"Jaccard: {ten}"
    )


# 5. Kiem tra ket hop ba phuong phap AIM

df = cac_bang["chr22_fold1_ket_hop.csv"]

kiem_tra(
    (
        df["Union"]
        == df["Chi_mot_phuong_phap"]
        + df["Dung_hai_phuong_phap"]
        + df["Intersection"]
    ).all(),
    "Sai Union"
)

kiem_tra(
    (
        df["Majority"]
        == df["Dung_hai_phuong_phap"]
        + df["Intersection"]
    ).all(),
    "Sai Majority"
)

kiem_tra(
    (
        df["GST"] + df["In"] + df["MI"]
        == df["Chi_mot_phuong_phap"]
        + 2 * df["Dung_hai_phuong_phap"]
        + 3 * df["Intersection"]
    ).all(),
    "Sai tong SNP cua ba phuong phap"
)


# 6. Kiem tra nguong Top AIM

df = cac_bang["chr22_fold1_nguong_top.csv"]

kiem_tra(
    (
        df["So_SNP_thuc_te"]
        >= df["So_SNP_muc_tieu"]
    ).all(),
    "Sai so SNP tai ranh gioi dong diem"
)

kiem_tra_gan_bang(
    df["Ty_le_thuc_te_pct"],
    df["So_SNP_thuc_te"] / 419156 * 100,
    "Ty le Top AIM"
)


# 7. Kiem tra ma tran Spearman

df = cac_bang["chr22_fold1_spearman.csv"]

ma_tran = df.set_index("Phuong_phap")

kiem_tra(
    set(ma_tran.index) == set(ma_tran.columns),
    "Sai nhan ma tran Spearman"
)

ma_tran = ma_tran.reindex(
    columns=ma_tran.index
).to_numpy(dtype=float)

kiem_tra(
    np.isfinite(ma_tran).all()
    and (np.abs(ma_tran) <= 1).all(),
    "Sai pham vi Spearman"
)

kiem_tra_gan_bang(
    ma_tran,
    ma_tran.T,
    "Tinh doi xung Spearman"
)

kiem_tra_gan_bang(
    np.diag(ma_tran),
    np.ones(6),
    "Duong cheo Spearman"
)


# 8. Kiem tra AIM theo gia dinh

phan_bo = cac_bang["phan_bo_mau_dai_dien.csv"]

kiem_tra(
    phan_bo["Population"].nunique() == 26,
    "Sai so Population"
)

kiem_tra(
    phan_bo["So_ca_the_training"].sum() == 2049
    and phan_bo["So_ca_the_dai_dien"].sum() == 1186,
    "Sai so ca the training va dai dien"
)

kiem_tra(
    (phan_bo["So_ca_the_dai_dien"] > 0).all()
    and (
        phan_bo["So_ca_the_dai_dien"]
        <= phan_bo["So_ca_the_training"]
    ).all(),
    "Sai phan bo mau dai dien"
)

df = cac_bang["so_sanh_diem.csv"]

kiem_tra_gan_bang(
    df["Delta_mean"],
    df["Mean_dai_dien"] - df["Mean_day_du"],
    "Delta mean AIM"
)

kiem_tra(
    df["Spearman"].between(-1, 1).all()
    and df["Spearman_MAC_ge_5"].between(-1, 1).all()
    and (df["MAE"] >= 0).all(),
    "Sai thong ke AIM theo gia dinh"
)

df_mac = cac_bang["so_sanh_theo_mac.csv"]

kiem_tra(
    (
        df_mac.groupby("Phuong_phap")["So_SNP"].sum()
        == 419156
    ).all(),
    "Sai tong SNP theo nhom MAC"
)

df_top = cac_bang["so_sanh_top.csv"]

kiem_tra_gan_bang(
    df_top["Retention_pct"],
    df_top["Giao"] / df_top["So_SNP_day_du"] * 100,
    "Retention AIM theo gia dinh"
)

kiem_tra(
    (
        df_top["Hop"]
        == df_top["So_SNP_day_du"]
        + df_top["So_SNP_dai_dien"]
        - df_top["Giao"]
    ).all(),
    "Sai Hop SNP theo gia dinh"
)

kiem_tra(
    (
        df_top["Top_day_du_MAC_0"]
        <= df_top["Top_day_du_MAC_lt_5"]
    ).all()
    and (
        df_top["Top_day_du_MAC_lt_5"]
        <= df_top["So_SNP_day_du"]
    ).all(),
    "Sai thong ke MAC trong Top AIM"
)


# 9. Kiem tra khao sat luoi LD

df_ld = cac_bang["khao_sat_luoi_ld.csv"]

kiem_tra(
    not df_ld.duplicated(
        ["Cua_so_kb", "Nguong_r2"]
    ).any(),
    "Trung cau hinh luoi LD"
)

kiem_tra(
    df_ld["Nguong_r2"].between(0, 1).all()
    and (df_ld["Cua_so_kb"] > 0).all(),
    "Sai cau hinh LD"
)

tong_snp_ld = (
    df_ld["So_SNP_co_LD"]
    + df_ld["So_SNP_co_lap"]
)

for phuong_phap in ["GST_5", "In_5", "MI_5"]:

    kiem_tra(
        (
            df_ld[f"Giu_{phuong_phap}"]
            + df_ld[f"Loai_{phuong_phap}"]
            == tong_snp_ld
        ).all(),
        f"Sai so SNP sau LD: {phuong_phap}"
    )


# 10. Kiem tra r2 cua ba SNP

df = cac_bang["ld_ba_snp_khao_sat.csv"]

cot_r2 = [
    "Gop", "AFR", "AMR", "EAS", "EUR", "SAS"
]

gia_tri_r2 = df[cot_r2].to_numpy(dtype=float)

r2_hop_le = gia_tri_r2[
    ~np.isnan(gia_tri_r2)
]

kiem_tra(
    np.isfinite(r2_hop_le).all()
    and (r2_hop_le >= 0).all()
    and (r2_hop_le <= 1).all(),
    "Sai pham vi r2"
)

so_r2_khong_xac_dinh = int(
    np.isnan(gia_tri_r2).sum()
)


# 11. Kiem tra chien luoc LD

df = cac_bang["so_sanh_chien_luoc_ld.csv"]

kiem_tra(
    (
        df["Giu_union"]
        <= df["So_SNP_union_ban_dau"]
    ).all()
    and (
        df["Giu_top_rieng"]
        <= df["So_SNP_top_ban_dau"]
    ).all(),
    "Sai so SNP sau pruning"
)

kiem_tra_gan_bang(
    df["Giam_union_pct"],
    (
        1 - df["Giu_union"]
        / df["So_SNP_union_ban_dau"]
    ) * 100,
    "Ty le giam Union"
)

kiem_tra_gan_bang(
    df["Giam_top_pct"],
    (
        1 - df["Giu_top_rieng"]
        / df["So_SNP_top_ban_dau"]
    ) * 100,
    "Ty le giam Top rieng"
)

kiem_tra(
    (
        df["Hop"]
        == df["Giu_union"]
        + df["Giu_top_rieng"]
        - df["Giao"]
    ).all(),
    "Sai Hop SNP sau LD"
)


# 12. Kiem tra LD theo Superpopulation

df = cac_bang["so_sanh_ld_sieu_population.csv"]

cac_sieu_population = {
    "AFR", "AMR", "EAS", "EUR", "SAS"
}

kiem_tra(
    set(df["Superpopulation"]) == cac_sieu_population,
    "Sai danh sach Superpopulation"
)

kiem_tra(
    df["So_ca_the"].sum() == 2049,
    "Sai so ca the khao sat LD"
)

kiem_tra_gan_bang(
    df["Delta_mean"],
    df["Mean_r2_local"] - df["Mean_r2_gop"],
    "Delta mean r2"
)

for nguong in ["0.2", "0.5", "0.8"]:

    kiem_tra(
        df[f"Jaccard_{nguong}"].between(0, 1).all(),
        f"Sai Jaccard LD {nguong}"
    )


# 13. Kiem tra Greedy truc tiep

for ten in [
    "so_sanh_greedy.csv",
    "so_sanh_greedy_local.csv"
]:

    df = cac_bang[ten]

    kiem_tra(
        (df["So_SNP_sai_khac"] == 0).all(),
        f"Greedy khong khop: {ten}"
    )

    kiem_tra(
        (df["So_cap_day_du"] > 0).all()
        and (df["So_cap_tinh_truc_tiep"] >= 0).all()
        and (
            df["So_cap_tinh_truc_tiep"]
            <= df["So_cap_day_du"]
        ).all(),
        f"Sai so cap LD: {ten}"
    )

    kiem_tra_gan_bang(
        df["Giam_so_cap_pct"],
        (
            1 - df["So_cap_tinh_truc_tiep"]
            / df["So_cap_day_du"]
        ) * 100,
        f"Ty le giam so cap: {ten}"
    )


# 14. Kiem tra MAC local

df_mac_local = cac_bang["khao_sat_mac_local.csv"]

kiem_tra(
    set(df_mac_local["Superpopulation"])
    == cac_sieu_population,
    "Sai Superpopulation MAC local"
)

kiem_tra(
    df_mac_local["So_ca_the"].sum() == 2049,
    "Sai so ca the MAC local"
)

kiem_tra(
    (
        df_mac_local["So_SNP"]
        == df_mac_local["MAC_0"]
        + df_mac_local["MAC_1_4"]
        + df_mac_local["MAC_ge_5"]
    ).all(),
    "Sai tong SNP MAC local"
)

kiem_tra_gan_bang(
    df_mac_local["MAC_1_4_pct"],
    df_mac_local["MAC_1_4"]
    / df_mac_local["So_SNP"] * 100,
    "Ty le MAC local"
)

df = cac_bang["so_sanh_greedy_local.csv"]

kiem_tra(
    (
        df["So_SNP_giu"]
        <= df["So_SNP_ban_dau"]
    ).all()
    and (
        df["Giu_MAC_1_4"]
        <= df["So_SNP_giu"]
    ).all(),
    "Sai so SNP Greedy local"
)


# 15. Sao chep ket qua

ket_qua.mkdir(
    parents=True,
    exist_ok=True
)

thu_muc_script.mkdir(
    parents=True,
    exist_ok=True
)

so_file_sao_chep = 0

for file, tm_dich, so_dong in danh_sach_file:

    dich = ket_qua / tm_dich

    dich.mkdir(
        parents=True,
        exist_ok=True
    )

    file_dich = dich / file.name

    shutil.copy2(file, file_dich)

    kiem_tra(
        tinh_sha256(file) == tinh_sha256(file_dich),
        f"Sao chep khong khop: {file.name}"
    )

    so_file_sao_chep += 1


# 16. README

readme = """# Pilot Study - AIM Selection

## Phạm vi

Các khảo sát được thực hiện trên nhiễm sắc thể 22,
fold 1 của tập training.

Đây là kết quả khảo sát phương pháp, không phải
kết quả đánh giá toàn bộ genome hoặc tập Test.

## Quy mô

- 2.049 cá thể training.
- 1.186 cá thể đại diện gia đình.
- 419.156 SNP trong khảo sát điểm AIM.
- 26 population và 5 superpopulation.
- 16 bảng CSV với tổng cộng 306 dòng dữ liệu.

## 01_So_sanh_diem_AIM

So sánh GST, In và MI ở cấp 5 superpopulation
và cấp 26 population.

Nội dung gồm phân vị điểm, tương quan Spearman,
Jaccard, ngưỡng Top và các chiến lược kết hợp SNP.

Các tỷ lệ Top khảo sát gồm 0,1%, 0,5%, 1%,
2%, 5% và 10%.

Giữ toàn bộ SNP đồng điểm tại ranh giới Top.

## 02_AIM_theo_gia_dinh

So sánh điểm AIM giữa toàn bộ cá thể training
và tập cá thể đại diện gia đình.

Đánh giá sự thay đổi điểm, MAE, tương quan
Spearman, độ ổn định thứ hạng và tập Top SNP.

Không lọc lại MAC khi tính điểm trên tập đại diện.

Khảo sát cung cấp bằng chứng về độ nhạy của
điểm AIM đối với cấu trúc gia đình.

## 03_Khao_sat_LD

Khảo sát cửa sổ LD, ngưỡng r², chiến lược Union
và Top riêng, LD gộp và LD theo superpopulation.

Đối chiếu Greedy trực tiếp với phương pháp
tính các cặp LD đầy đủ.

Variant ID trong bảng khảo sát ba SNP là
định danh biến thể, không phải định danh cá thể.

NaN trong bảng r² được giữ nguyên từ dữ liệu nguồn,
không được thay thế bằng 0.

## 04_LD_local

Khảo sát phân bố MAC và Greedy LD pruning
trong từng superpopulation.

## Kiểm chứng

- Kiểm tra số dòng của 16 bảng.
- Đối chiếu SHA256 của 8 bảng với checkpoint.
- Kiểm tra SHA256 của toàn bộ 16 bảng sau sao chép.
- Tính lại các thống kê có thể kiểm tra từ bảng tổng hợp.

Không tính lại điểm AIM hoặc LD từ genotype.

## Giới hạn

- Không sử dụng tập Test.
- Không công bố genotype hoặc danh sách SampleID.
- Không công bố toàn bộ điểm AIM theo SNP.
- Không suy rộng kết quả pilot thành kết quả toàn genome.
- Không sử dụng pilot như một đánh giá độc lập.
- Chưa lựa chọn cấu hình AIM, LD, model hoặc
  kích thước panel tối ưu cuối cùng.

Các kết quả toàn genome và 5 fold được lưu riêng
trong thư mục 07_AIM_Selection.
"""

(ket_qua / "README.md").write_text(
    readme,
    encoding="utf-8"
)

shutil.copy2(
    Path(__file__),
    thu_muc_script / Path(__file__).name
)


# 17. Bao cao

print("Pilot Study: NST 22, Fold 1")

print(f"SHA256 checkpoint: {len(sha_dau_ra)}/8 OK")

print("So sanh diem AIM: 5/5 bang OK")

print("AIM theo gia dinh: 4/4 bang OK")

print("Khao sat LD: 5/5 bang OK")

print("LD local: 2/2 bang OK")

print(
    f"So ca the training/dai dien: "
    f"{2049}/{1186}"
)

print("So SNP khao sat AIM: 419,156")

print(
    f"Gia tri r2 khong xac dinh: "
    f"{so_r2_khong_xac_dinh}"
)

print("Greedy truc tiep: 27/27 OK")

print("Greedy local: 45/45 OK")

print(
    f"SHA256 sao chep: "
    f"{so_file_sao_chep}/16 OK"
)

print(f"So bang da xuat: {so_file_sao_chep}")

print(f"Tong so dong: {tong_so_dong}")

print(f"Ket qua: {ket_qua}")

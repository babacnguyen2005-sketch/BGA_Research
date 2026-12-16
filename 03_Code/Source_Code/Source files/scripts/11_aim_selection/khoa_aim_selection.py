"""
Kiểm toán và khóa kết quả AIM Selection.

1. Tổng số tổ hợp tính điểm AIM:

    N_AIM = 22 * 5 = 110

2. Tổng số tổ hợp LD:

    N_LD = 22 * 5 * 7 = 770

3. Tổng số lượt Greedy:

    N_greedy = 770 * 3 * 3 * 3 = 20790

4. Tổng số mảng thứ hạng:

    N_rank = 5 * 7 * 27 = 945

5. Tổng số cấu hình panel:

    N_panel = 945 * 2 = 1890

6. Kích thước khả dụng chung:

    K_chung = min(N_panel_i)

    N_panel_i: Số SNP có trong cấu hình i.

    K_chung là giới hạn kích thước mà mọi
    cấu hình hiện tại đều đáp ứng được.

    Không phải kích thước panel tối ưu.

7. Kiểm tra tính toàn vẹn:

    SHA256_thuc_te = SHA256_checkpoint

8. Kiểm tra phân chia dữ liệu:

    Training giao Test = tap rong

    Training hop Test = Toan bo mau

    Family_Training giao Family_Test = tap rong

Khóa kết quả đã kiểm chứng của Phần 7.
Không sửa checkpoint hoặc file khóa QC cũ.
Không cố định phương pháp AIM, ngưỡng LD,
chiến lược lựa chọn hoặc kích thước panel.
Không đọc genotype Test.
"""

from pathlib import Path
from itertools import product
import sys

import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

aim = goc / "data/processed/aim_selection"

cac_fold = list(range(1, 6))

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

hash_nguon = {}

file_khoa_aim = aim / "khoa_aim_selection.json"

if file_khoa_aim.exists():
    raise SystemExit(
        "File khóa AIM Selection đã tồn tại."
    )


def lay_hash(file):

    ten = file.relative_to(goc).as_posix()

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    return hash_nguon[ten]


def kiem_tra_hash(ds):

    for ten, ma_bam in ds.items():

        assert lay_hash(goc / ten) == ma_bam, ten


def kiem_tra_file(file, ds):

    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    assert lay_hash(file) == ds[ten], ten


def doc_checkpoint(file):

    cp = doc_json(file)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:

        kiem_tra_hash(cp[nhom])

    lay_hash(file)

    return cp


# Kiểm tra kết quả AIM Scoring
file_cp_diem = (
    aim / "diem_aim/tong_hop_genome.json"
)

cp_diem = doc_checkpoint(file_cp_diem)

assert cp_diem["So_NST"] == 22
assert cp_diem["So_fold"] == 5
assert cp_diem["So_to_hop"] == 110
assert cp_diem["So_cot_diem"] == 21

assert cp_diem["MAC_toi_thieu"] == 5

assert cp_diem["Kiem_tra_MI_ge_In"] is True

assert cp_diem["Loc_theo_diem_AIM"] is False

for nhom in [
    "SHA256_checkpoint",
    "SHA256_danh_sach_SNP",
    "SHA256_mang_diem"
]:

    kiem_tra_hash(cp_diem[nhom])


# Kiểm tra kết quả LD pruning
file_cp_ld = (
    aim / "ld_genome/tong_hop/checkpoint.json"
)

cp_ld = doc_checkpoint(file_cp_ld)

assert cp_ld["So_fold"] == 5
assert cp_ld["So_NST"] == 22
assert cp_ld["So_cap_phan_loai"] == 7
assert cp_ld["So_to_hop"] == 770

assert cp_ld["So_luot_greedy"] == 20790
assert cp_ld["So_khop_pilot_local"] == 45

assert cp_ld["So_cau_hinh_panel"] == 1890
assert cp_ld["So_so_sanh_jaccard"] == 3780

assert cp_ld["Tong_luot_MAC_0"] == 0
assert cp_ld["Tong_luot_MAC_1_4"] == 0

assert cp_ld["Dung_giao_fold_de_loc"] is False

assert cp_ld["Co_dinh_nguong_LD"] is False

assert cp_ld["Co_dinh_kich_thuoc_panel"] is False


# Kiểm tra kết quả xây dựng panel
thu_muc_panel = aim / "panel_ung_vien"

thu_muc_tong_hop = thu_muc_panel / "tong_hop"

file_cp_panel = (
    thu_muc_tong_hop / "checkpoint.json"
)

cp_panel = doc_checkpoint(file_cp_panel)

assert cp_panel["So_to_hop"] == 35

assert cp_panel["So_mang_thu_hang"] == 945

assert cp_panel["So_cau_hinh_panel"] == 1890

assert cp_panel["So_cap_so_sanh"] == 50085

assert cp_panel["So_cap_tong_hop_5_fold"] == 10017

assert cp_panel["Kiem_tra_mask_LD"] is True

assert cp_panel["Kiem_tra_tien_to_chung"] is True

assert cp_panel["Loai_cau_hinh"] is False

assert cp_panel["Co_dinh_kich_thuoc_panel"] is False

assert cp_panel["So_cau_hinh_co_diem_0"] == 0

assert (
    cp_panel["Tong_luot_SNP_ung_vien"]
    == cp_ld["Tong_luot_SNP_ung_vien"]
)

kiem_tra_file(
    file_cp_ld,
    cp_panel["SHA256_nguon"]
)


# Kiểm tra file khóa QC cũ
file_khoa_qc = (
    splits / "khoa_thiet_ke_thuc_nghiem.json"
)

kiem_tra_file(
    file_khoa_qc,
    cp_ld["SHA256_nguon"]
)

khoa_qc = doc_json(file_khoa_qc)

qc = khoa_qc["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["GenomeBuild"] == "GRCh38"

assert qc["MAC_toi_thieu"] == 5

assert qc["QC_rieng_theo_fold"] is True

assert qc["Dung_giao_5_fold_de_loc"] is False

assert qc["Su_dung_test_de_loc"] is False


# Kiểm tra toàn bộ 35 checkpoint thứ hạng
tong_snp = 0
tong_mang = 0
tong_cau_hinh = 0

for fold, cap in product(
    cac_fold, cac_cap
):

    file = (
        thu_muc_panel
        / f"fold{fold}/{cap}/checkpoint.json"
    )

    kiem_tra_file(
        file,
        cp_panel["SHA256_nguon"]
    )

    cp = doc_json(file)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"

    assert cp["Fold"] == fold
    assert cp["Cap"] == cap

    assert cp["So_NST"] == 22

    assert cp["So_mang_thu_hang"] == 27

    assert cp["So_cau_hinh_panel"] == 54

    assert cp["Xep_hang_toan_genome"] is True

    assert cp["Top_rieng_la_phan_dau_union"] is True

    assert cp["Co_dinh_kich_thuoc_panel"] is False

    kiem_tra_hash(cp["SHA256_dau_ra"])

    tong_snp += cp["So_SNP_ung_vien"]

    tong_mang += cp["So_mang_thu_hang"]

    tong_cau_hinh += cp["So_cau_hinh_panel"]

assert tong_snp == 12961065

assert tong_snp == cp_panel["Tong_luot_SNP_ung_vien"]

assert tong_mang == 945

assert tong_cau_hinh == 1890


# Kiểm tra Training, Validation và Test
file_train = splits / "train_samples.txt"

file_test = splits / "test_samples.txt"

file_cv = splits / "cv_folds.csv"

file_split = splits / "chia_train_test.csv"

train = file_train.read_text(
    encoding="utf-8"
).splitlines()

test = file_test.read_text(
    encoding="utf-8"
).splitlines()

assert len(train) == 2561
assert len(test) == 641

tap_train = set(train)
tap_test = set(test)

assert len(tap_train) == len(train)
assert len(tap_test) == len(test)

assert not (tap_train & tap_test)

assert len(tap_train | tap_test) == 3202

kiem_tra_file(
    file_cv,
    cp_ld["SHA256_nguon"]
)

cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique

assert set(cv["SampleID"]) == tap_train

assert not (
    set(cv["SampleID"]) & tap_test
)

assert sorted(
    cv["CV_Fold"].unique()
) == cac_fold

assert cv["FamilyGroupFinal"].notna().all()

assert (
    cv.groupby("FamilyGroupFinal")[
        "CV_Fold"
    ].nunique() == 1
).all()

chia = pd.read_csv(file_split)

assert chia["SampleID"].is_unique

assert set(chia["SampleID"]) == (
    tap_train | tap_test
)

assert chia["FamilyGroupFinal"].notna().all()

gia_dinh_train = set(
    chia.loc[
        chia["SampleID"].isin(tap_train),
        "FamilyGroupFinal"
    ]
)

gia_dinh_test = set(
    chia.loc[
        chia["SampleID"].isin(tap_test),
        "FamilyGroupFinal"
    ]
)

assert not (
    gia_dinh_train & gia_dinh_test
)

assert len(gia_dinh_train) == 1480

assert len(gia_dinh_test) == 369

# Đối chiếu nhóm gia đình và nhãn CV
chia_train = chia.set_index(
    "SampleID"
).loc[cv["SampleID"]]

for cot in [
    "Population",
    "Superpopulation",
    "FamilyGroupFinal"
]:

    assert (
        chia_train[cot].to_numpy()
        == cv[cot].to_numpy()
    ).all(), cot

thong_ke_fold = {}

for fold in cac_fold:

    tap_validation = set(
        cv.loc[
            cv["CV_Fold"] == fold,
            "SampleID"
        ]
    )

    tap_huan_luyen = set(
        cv.loc[
            cv["CV_Fold"] != fold,
            "SampleID"
        ]
    )

    assert not (
        tap_huan_luyen & tap_validation
    )

    assert (
        tap_huan_luyen | tap_validation
    ) == tap_train

    thong_ke_fold[str(fold)] = {
        "Training": len(tap_huan_luyen),
        "Validation": len(tap_validation)
    }

for file in [
    file_train,
    file_test,
    file_split
]:

    lay_hash(file)


# Kiểm tra báo cáo panel đầy đủ
file_bang_panel = (
    thu_muc_tong_hop
    / "kiem_tra_panel_day_du.csv"
)

kiem_tra_file(
    file_bang_panel,
    cp_panel["SHA256_dau_ra"]
)

bang = pd.read_csv(
    file_bang_panel,
    dtype={"Cap": str}
)

assert len(bang) == 1890

assert (
    bang.groupby(["Fold", "Cap"]).size() == 54
).all()

assert not bang.duplicated([
    "Fold",
    "Cap",
    "Ma_cau_hinh"
]).any()

assert (bang["So_SNP_giu"] > 0).all()

assert (bang["So_SNP_diem_0"] == 0).all()

assert pd.api.types.is_bool_dtype(
    bang["Trung_panel_day_du"]
)

assert not bang["Trung_panel_day_du"].any()

assert (
    bang.groupby(["Fold", "Cap"])[
        "SHA256_tap_SNP"
    ].nunique() == 54
).all()


# Giới hạn kích thước panel khả dụng
k_chung = int(
    bang["So_SNP_giu"].min()
)

k_lon_nhat = int(
    bang["So_SNP_giu"].max()
)

gioi_han_theo_cap = {}

for cap in cac_cap:

    ds = bang.loc[
        bang["Cap"] == cap,
        "So_SNP_giu"
    ]

    assert len(ds) == 270

    gioi_han_theo_cap[cap] = {
        "K_chung": int(ds.min()),
        "K_lon_nhat": int(ds.max())
    }


# Kiểm tra tiền tố chung trên 5 fold
file_tien_to = (
    thu_muc_tong_hop
    / "tien_to_chung_5_fold.csv"
)

kiem_tra_file(
    file_tien_to,
    cp_panel["SHA256_dau_ra"]
)

tien_to = pd.read_csv(
    file_tien_to,
    dtype={"Cap": str}
)

assert len(tien_to) == 10017

assert (tien_to["So_fold"] == 5).all()

assert (
    tien_to["Tien_to_chung_min"] >= 0
).all()

assert (
    tien_to["Tien_to_chung_min"]
    <= tien_to["Tien_to_chung_max"]
).all()

so_cap_co_tien_to = int(
    (tien_to["Tien_to_chung_min"] > 0).sum()
)


# Khóa kết quả Phần 7
ghi_json(
    file_khoa_aim,
    {
        "Trang_thai": "DA_KHOA_KET_QUA",
        "Phan": 7,
        "GenomeBuild": "GRCh38",
        "NST": list(range(1, 23)),
        "So_fold": 5,
        "So_ca_the_train": len(train),
        "So_ca_the_test": len(test),
        "So_nhom_gia_dinh_train": len(gia_dinh_train),
        "So_nhom_gia_dinh_test": len(gia_dinh_test),
        "Thong_ke_CV": thong_ke_fold,
        "MAC_toi_thieu_QC": 5,
        "So_cap_phan_loai": 7,
        "Cap_phan_loai": cac_cap,
        "Phuong_phap_AIM": [
            "GST", "In", "MI"
        ],
        "Top_pct_khao_sat": [
            0.1, 0.5, 1.0
        ],
        "Giu_dong_diem_tai_nguong_top": True,
        "Cau_hinh_LD_khao_sat": [
            [100, 0.8],
            [500, 0.5],
            [500, 0.2]
        ],
        "Chien_luoc": [
            "Union",
            "Top_rieng"
        ],
        "So_to_hop_AIM": 110,
        "So_cot_diem_AIM": 21,
        "So_to_hop_LD": 770,
        "So_luot_greedy": 20790,
        "So_so_sanh_Jaccard": 3780,
        "So_mang_thu_hang": tong_mang,
        "So_cau_hinh_panel": tong_cau_hinh,
        "Tong_luot_SNP_ung_vien": tong_snp,
        "Tong_luot_MAC_duoi_5": 0,
        "So_cau_hinh_co_diem_0": 0,
        "So_cau_hinh_trung_day_du_trong_fold_cap": 0,
        "So_cap_co_tien_to_chung_5_fold": (
            so_cap_co_tien_to
        ),
        "K_chung": k_chung,
        "K_lon_nhat": k_lon_nhat,
        "Gioi_han_k_theo_cap": gioi_han_theo_cap,
        "K_chung_la_k_toi_uu": False,
        "Loc_lai_MAC_local": False,
        "Dung_giao_fold_de_loc": False,
        "AIM_scoring_rieng_theo_fold": True,
        "LD_rieng_theo_fold": True,
        "Co_dinh_phuong_phap_AIM": False,
        "Co_dinh_nguong_LD": False,
        "Co_dinh_chien_luoc": False,
        "Co_dinh_kich_thuoc_panel": False,
        "Fit_panel_toan_train_cuoi_cung": False,
        "CV_la_danh_gia_phat_trien": True,
        "Doc_genotype_test": False,
        "Danh_gia_test_cuoi_cung": False,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ])
    }
)

print("Số cấu hình panel:", tong_cau_hinh)

print("Số SNP khả dụng chung:", k_chung)

print(
    "Số cặp có tiền tố chung trên 5 fold:",
    so_cap_co_tien_to
)

print("\nGiới hạn kích thước panel")

print(
    pd.DataFrame.from_dict(
        gioi_han_theo_cap,
        orient="index"
    ).to_string()
)

print(
    "\nSHA256 khóa AIM:",
    tinh_sha256(file_khoa_aim)
)

print("Phần 7: ĐÃ KHÓA KẾT QUẢ")
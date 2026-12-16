from pathlib import Path
from collections import Counter
from itertools import combinations
import csv
import shutil
import math

from kiem_tra_maf_mac import (
    goc, splits, dau_ra,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

qc_genome = dau_ra.parent
thu_muc = dau_ra / "mac5_khao_sat"
missingness = qc_genome / "missingness/toan_train"

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)

assert khoa["Trang_thai"] == "DA_CO_DINH"
assert "QC_genome" not in khoa

qc_cau_truc = khoa["QC_cau_truc"]

assert qc_cau_truc["Trang_thai"] == "DA_CO_DINH"
assert qc_cau_truc["Nhom_giu"] == ["A", "B1"]
assert qc_cau_truc["Nhom_loai"] == ["C"]

tong_snp = qc_cau_truc["So_SNP_giu"]

hash_da_kiem_tra = {}


def kiem_tra_hash(ds, thu_muc_goc=goc):
    for ten, ma_bam in ds.items():
        file = (thu_muc_goc / ten).resolve()

        if file not in hash_da_kiem_tra:
            hash_da_kiem_tra[file] = tinh_sha256(file)

        assert hash_da_kiem_tra[file] == ma_bam, ten


# Kiểm tra thiết kế thực nghiệm và QC cấu trúc
kiem_tra_hash(khoa["SHA256_file_dau_vao"])
kiem_tra_hash(khoa["SHA256_danh_sach_CV"], splits)

kiem_tra_hash(qc_cau_truc["SHA256_file"])
kiem_tra_hash(qc_cau_truc["SHA256_bao_cao_NST"])

cau_hinh_split = doc_json(splits / "cau_hinh_split.json")

for ten in ["train_samples.txt", "test_samples.txt"]:
    kiem_tra_hash({
        ten: cau_hinh_split["SHA256_file_dau_ra"][ten]
    }, splits)

train = set(
    (splits / "train_samples.txt").read_text().splitlines()
)

test = set(
    (splits / "test_samples.txt").read_text().splitlines()
)

assert len(train) == 2561
assert len(test) == 641
assert not train & test

# Kiểm tra Missingness trên 22 NST
file_missing_nst = missingness / "missingness_theo_nst.csv"
file_missing_mau = missingness / "missingness_theo_ca_the.csv"

with file_missing_nst.open(
    encoding="utf-8-sig", newline=""
) as f:
    missing_nst = list(csv.DictReader(f))

assert len(missing_nst) == 22
assert {int(r["NST"]) for r in missing_nst} == set(range(1, 23))

tong_genotype = 0
snp_theo_nst = {}
cac_file_missing = [file_missing_nst, file_missing_mau]

for r in missing_nst:
    nst = int(r["NST"])
    so_snp = int(r["So_SNP"])

    file_kiem_ke = (
        qc_genome / f"cau_truc/chr{nst}_kiem_ke.json"
    )

    d = doc_json(file_kiem_ke)

    assert so_snp == (
        d["Tong_SNP_PVAR"] - d["So_SNP_theo_nhan"]["C"]
    )

    assert int(r["So_ca_the"]) == len(train)
    assert int(r["So_missing"]) == 0
    assert int(r["So_genotype"]) == so_snp * len(train)

    snp_theo_nst[nst] = so_snp
    tong_genotype += int(r["So_genotype"])

    file_smiss = missingness / f"chr{nst}_train.smiss"
    cac_file_missing.append(file_smiss)

    da_gap = set()

    with file_smiss.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        for dong in f:
            x = dict(zip(cot, dong.split()))

            mau = x["IID"]

            assert mau not in da_gap
            assert int(x["MISSING_CT"]) == 0
            assert int(x["OBS_CT"]) == so_snp

            da_gap.add(mau)

    assert da_gap == train

assert sum(snp_theo_nst.values()) == tong_snp
assert tong_genotype == len(train) * tong_snp

with file_missing_mau.open(
    encoding="utf-8-sig", newline=""
) as f:
    cac_mau = list(csv.DictReader(f))

assert len(cac_mau) == len(train)
assert {r["SampleID"] for r in cac_mau} == train

for r in cac_mau:
    assert int(r["So_SNP"]) == tong_snp
    assert int(r["So_missing"]) == 0

# Kiểm tra MAF/MAC của từng fold
cac_fold = range(1, 6)

tong_hop_fold = {}
cac_file_tong_hop = []

for fold in cac_fold:
    file = dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
    d = doc_json(file)

    assert d["Trang_thai"] == "DA_KIEM_CHUNG"
    assert d["Fold"] == fold
    assert d["So_NST"] == 22
    assert d["Tong_SNP"] == tong_snp
    assert d["So_allele"] == 2 * d["So_ca_the"]

    for nhom in [
        "SHA256_dau_vao_chung",
        "SHA256_phan_bo_NST",
        "SHA256_checkpoint_NST",
        "SHA256_dau_ra"
    ]:
        kiem_tra_hash(d[nhom])

    assert len(d["SHA256_checkpoint_NST"]) == 22
    assert len(d["SHA256_phan_bo_NST"]) == 22

    for nst in range(1, 23):
        cp = dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
        ten = cp.relative_to(goc).as_posix()

        assert ten in d["SHA256_checkpoint_NST"]

        c = doc_json(cp)

        assert c["NST"] == nst
        assert c["Fold"] == fold
        assert c["So_ca_the"] == d["So_ca_the"]
        assert c["So_allele"] == d["So_allele"]
        assert c["So_SNP"] == snp_theo_nst[nst]

        kiem_tra_hash(c["SHA256_dau_vao"])
        kiem_tra_hash(c["SHA256_dau_ra"])

    tong_hop_fold[fold] = d
    cac_file_tong_hop.append(file)

# Kiểm tra danh sách SNP sau MAC >= 5
file_tong_hop = thu_muc / "tong_hop_genome.json"
tong_hop = doc_json(file_tong_hop)

assert tong_hop["Trang_thai"] == "DA_KIEM_CHUNG"
assert tong_hop["Nguong_MAC"] == 5
assert tong_hop["So_NST"] == 22
assert tong_hop["Tong_SNP"] == tong_snp
assert len(tong_hop["SHA256_checkpoint"]) == 22

kiem_tra_hash(tong_hop["SHA256_checkpoint"])
kiem_tra_hash(tong_hop["SHA256_dau_ra"])

dem = Counter()
so_snp_giu = Counter()
so_danh_sach = 0

for nst in range(1, 23):
    file = thu_muc / f"chr{nst}_checkpoint.json"

    assert file.relative_to(goc).as_posix() in (
        tong_hop["SHA256_checkpoint"]
    )

    d = doc_json(file)

    assert d["NST"] == nst
    assert d["Nguong_MAC"] == 5
    assert d["So_SNP"] == snp_theo_nst[nst]

    kiem_tra_hash(d["SHA256_nguon"])
    kiem_tra_hash(d["SHA256_dau_ra"])

    ma_nst = Counter({
        int(ma): n for ma, n in d["Phan_bo_ma"].items()
    })

    assert all(
        0 <= ma < 32 and n >= 0
        for ma, n in ma_nst.items()
    )

    assert sum(ma_nst.values()) == d["So_SNP"]

    for fold in cac_fold:
        file_giu = thu_muc / f"chr{nst}_fold{fold}_mac5.txt"

        assert file_giu.relative_to(goc).as_posix() in (
            d["SHA256_dau_ra"]
        )

        so_giu = sum(
            n for ma, n in ma_nst.items()
            if ma & (1 << (fold - 1))
        )

        assert so_giu == d["So_SNP_giu"][str(fold)]

        so_snp_giu[fold] += so_giu
        so_danh_sach += 1

    dem.update(ma_nst)

assert so_danh_sach == 110
assert sum(dem.values()) == tong_snp

for fold in cac_fold:
    assert so_snp_giu[fold] == (
        tong_hop_fold[fold]["So_SNP_theo_MAC"]["5"]
    )

    assert so_snp_giu[fold] == (
        tong_hop["So_SNP_giu_theo_fold"][str(fold)]
    )

# Kiểm tra phân bố độ ổn định
dem_so_fold = Counter()

for ma, n in dem.items():
    dem_so_fold[ma.bit_count()] += n

for k in range(6):
    assert dem_so_fold[k] == (
        tong_hop["So_SNP_theo_so_fold"][str(k)]
    )

assert sum(
    k * n for k, n in dem_so_fold.items()
) == sum(so_snp_giu.values())

# Tính lại Jaccard từ bitmask
file_jaccard = thu_muc / "jaccard_genome.csv"

with file_jaccard.open(encoding="utf-8", newline="") as f:
    cac_cap = list(csv.DictReader(f))

assert len(cac_cap) == 10

jaccard = {}

for r in cac_cap:
    a = int(r["Fold_A"])
    b = int(r["Fold_B"])

    assert 1 <= a < b <= 5
    assert (a, b) not in jaccard

    giao = sum(
        n for ma, n in dem.items()
        if ma & (1 << (a - 1))
        and ma & (1 << (b - 1))
    )

    hop = so_snp_giu[a] + so_snp_giu[b] - giao

    assert giao == int(r["Giao"])
    assert hop == int(r["Hop"])
    assert so_snp_giu[a] == int(r["So_SNP_A"])
    assert so_snp_giu[b] == int(r["So_SNP_B"])

    j = giao / hop

    assert math.isclose(
        j, float(r["Jaccard"]), abs_tol=1e-12
    )

    jaccard[a, b] = j

assert set(jaccard) == set(combinations(cac_fold, 2))

jaccard_tb = sum(jaccard.values()) / len(jaccard)

# Ghi nhận các báo cáo khảo sát
file_population = (
    dau_ra / "theo_population/chr22_fold1/"
    "tong_hop_maf_population.json"
)

file_gia_dinh = (
    dau_ra / "theo_gia_dinh/chr22_fold1/"
    "tong_hop_mac_gia_dinh.json"
)

# Khóa bộ quy tắc QC
khoa["QC_genome"] = {
    "Trang_thai": "DA_CO_DINH",
    "GenomeBuild": "GRCh38",
    "Pham_vi_NST": list(range(1, 23)),
    "Loai_bien_the": "Biallelic SNP ACGT",
    "So_SNP_ban_dau": qc_cau_truc["So_SNP_ban_dau"],
    "So_SNP_sau_cau_truc": tong_snp,
    "Missingness": {
        "So_ca_the": len(train),
        "So_genotype": tong_genotype,
        "So_missing": 0,
        "So_SNP_loai": 0
    },
    "MAC_toi_thieu": 5,
    "MAF_toi_thieu": None,
    "MAC_phan_tich_do_nhay": [2, 3, 10],
    "Loc_HWE_quan_the_gop": False,
    "Giu_toan_bo_ca_the_training": True,
    "Population_AF": "Su_dung_trong_AIM_scoring",
    "Nhom_gia_dinh": "Danh_gia_do_on_dinh_AIM",
    "LD": "Thuc_hien_sau_AIM_scoring",
    "QC_rieng_theo_fold": True,
    "Dung_giao_5_fold_de_loc": False,
    "Su_dung_test_de_loc": False,
    "Ap_dung_cho_panel_tham_chieu": False,
    "So_SNP_cuoi_cung": "Xac_dinh_bang_thuc_nghiem",
    "Fit_QC_toan_train_cuoi_cung": "Chua_thuc_hien",
    "So_danh_sach_SNP": so_danh_sach,
    "So_SNP_giu_theo_fold": dict(so_snp_giu),
    "So_SNP_theo_so_fold": {
        str(k): dem_so_fold[k] for k in range(6)
    },
    "Jaccard_trung_binh": jaccard_tb,
    "Jaccard_min": min(jaccard.values()),
    "Jaccard_max": max(jaccard.values()),
    "SHA256_missingness": bam_cac_file(cac_file_missing),
    "SHA256_bao_cao": bam_cac_file([
        *cac_file_tong_hop,
        file_tong_hop,
        file_population,
        file_gia_dinh,
        Path(__file__).resolve()
    ])
}

file_sao_luu = splits / "khoa_thiet_ke_truoc_qc_genome.json"

if file_sao_luu.exists():
    assert tinh_sha256(file_sao_luu) == tinh_sha256(file_khoa)
else:
    shutil.copy2(file_khoa, file_sao_luu)

ghi_json(file_khoa, khoa)

print("Số NST:", len(snp_theo_nst))
print("Số danh sách SNP:", so_danh_sach)
print("Số SNP trước MAC:", tong_snp)
print("Số genotype missing:", 0)

print("\nFold\tSo SNP giu\tSo SNP loai")

for fold in cac_fold:
    print(
        fold,
        so_snp_giu[fold],
        tong_snp - so_snp_giu[fold],
        sep="\t"
    )

print("\nJaccard trung bình (%):", round(100 * jaccard_tb, 6))
print("MAC tối thiểu:", khoa["QC_genome"]["MAC_toi_thieu"])
print("SHA256 khóa thiết kế:", tinh_sha256(file_khoa))
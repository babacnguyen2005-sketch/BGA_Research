"""
Tính GST để đánh giá khả năng phân biệt ancestry của SNP.

Công thức:

    p_i = ALT1_CT_i / OBS_CT_i

    p_tb = sum(p_i)+ / K

    H_T = 2 * p_tb * (1 - p_tb)

    H_S = sum(2 * p_i * (1 - p_i)) / K

    GST = (H_T - H_S) / H_T

Trong đó:
    K: Số nhóm Population hoặc Superpopulation.
    p_i: Tần suất ALT allele của nhóm i.
    p_tb: Tần suất allele trung bình giữa các nhóm.
    H_T: Gene diversity toàn cục.
    H_S: Gene diversity trung bình trong các nhóm.

    GST = 0: Không có sự khác biệt về allele frequency.
    GST = 1: Mức độ phân hóa tối đa.
    Nếu H_T = 0, quy ước GST = 0 để xếp hạng.

Phương pháp:
    - Nei GST dạng plug-in.
    - Trọng số bằng nhau giữa các nhóm.
    - Gộp allele count khi tính AF của Superpopulation.
    - Tính GST_5 và GST_26.
    - Chỉ sử dụng SNP đạt MAC >= 5.
    - Chỉ sử dụng cá thể Training của fold tương ứng.
    - Không sử dụng Validation và Test để tính điểm.
"""
from pathlib import Path
from collections import Counter
from itertools import zip_longest
from contextlib import ExitStack
import csv
import heapq
import math
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits, dau_ra,
    doc_json, ghi_json, ghi_csv,
    tinh_sha256, bam_cac_file
)

nst = 22
fold = 1

thu_muc = dau_ra / f"theo_population/chr{nst}_fold{fold}"
thu_muc_qc = dau_ra / "mac5_khao_sat"

dau_ra_gst = goc / "data/processed/aim_selection/gst"
dau_ra_gst.mkdir(parents=True, exist_ok=True)

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

hash_nguon = {}


def kiem_tra_file(file, bao_cao):
    ten = file.relative_to(goc).as_posix()

    cac_hash = [
        d[ten]
        for d in bao_cao.values()
        if isinstance(d, dict) and ten in d
    ]

    assert cac_hash, f"Thiếu SHA256: {ten}"

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    assert all(
        h == hash_nguon[ten] for h in cac_hash
    ), ten


# Nguồn dữ liệu đã khóa
file_cv = splits / "cv_folds.csv"
kiem_tra_file(file_cv, khoa)

file_pop = thu_muc / "tong_hop_maf_population.json"
kiem_tra_file(file_pop, qc)

bao_cao_pop = doc_json(file_pop)

assert bao_cao_pop["NST"] == nst
assert bao_cao_pop["Fold"] == fold

file_qc = thu_muc_qc / "tong_hop_genome.json"
kiem_tra_file(file_qc, qc)

bao_cao_qc = doc_json(file_qc)

file_cp_qc = thu_muc_qc / f"chr{nst}_checkpoint.json"
kiem_tra_file(file_cp_qc, bao_cao_qc)

cp_qc = doc_json(file_cp_qc)

assert cp_qc["NST"] == nst
assert cp_qc["Nguong_MAC"] == qc["MAC_toi_thieu"]

file_snp = thu_muc_qc / f"chr{nst}_fold{fold}_mac5.txt"
kiem_tra_file(file_snp, cp_qc)

file_tong_hop = dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
kiem_tra_file(file_tong_hop, qc)

tong_hop_fold = doc_json(file_tong_hop)

assert tong_hop_fold["Fold"] == fold

file_cp = dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
kiem_tra_file(file_cp, tong_hop_fold)

cp = doc_json(file_cp)

assert cp["NST"] == nst
assert cp["Fold"] == fold

file_toan_cuc = dau_ra / f"chr{nst}_fold{fold}.acount"
kiem_tra_file(file_toan_cuc, cp)

# Chia mẫu theo Population
mau_theo_pop = {}
pop_sieu_pop = {}
da_gap = set()

with file_cv.open(encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        if int(r["CV_Fold"]) == fold:
            continue

        mau = r["SampleID"]
        pop = r["Population"]
        sieu_pop = r["Superpopulation"]

        assert mau not in da_gap
        da_gap.add(mau)

        mau_theo_pop.setdefault(pop, set()).add(mau)
        pop_sieu_pop.setdefault(pop, sieu_pop)

        assert pop_sieu_pop[pop] == sieu_pop

cac_pop = sorted(mau_theo_pop)
cac_sieu_pop = sorted(set(pop_sieu_pop.values()))

so_mau = len(da_gap)

assert so_mau == cp["So_ca_the"]
assert len(cac_pop) == 26
assert len(cac_sieu_pop) == 5

so_allele_pop = [
    2 * len(mau_theo_pop[pop])
    for pop in cac_pop
]

chi_so_sieu_pop = [
    cac_sieu_pop.index(pop_sieu_pop[pop])
    for pop in cac_pop
]

so_allele_sieu_pop = [0] * 5

for i, n in zip(chi_so_sieu_pop, so_allele_pop):
    so_allele_sieu_pop[i] += n

# Kiểm tra allele count của từng Population
cac_file = []

for pop in cac_pop:
    file = thu_muc / f"{pop}.acount"
    file_keep = thu_muc / f"{pop}.keep"
    file_cp_pop = thu_muc / f"{pop}_checkpoint.json"

    kiem_tra_file(file_cp_pop, bao_cao_pop)

    d = doc_json(file_cp_pop)

    assert d["Ten"] == pop
    assert d["So_ca_the"] == len(mau_theo_pop[pop])

    kiem_tra_file(file, d)
    kiem_tra_file(file_keep, d)

    with file_keep.open(encoding="utf-8") as f:
        assert f.readline().split() == ["#FID", "IID"]

        ds = [dong.split() for dong in f if dong.strip()]

    assert all(fid == iid for fid, iid in ds)
    assert len(ds) == len(mau_theo_pop[pop])
    assert {iid for fid, iid in ds} == mau_theo_pop[pop]

    cac_file.append(file)


def tinh_gst(tan_so):
    k = len(tan_so)
    p_tb = sum(tan_so) / k

    ht = 2 * p_tb * (1 - p_tb)

    if ht == 0:
        return 0.0

    hs = sum(
        2 * p * (1 - p) for p in tan_so
    ) / k

    gst = (ht - hs) / ht

    assert -1e-12 <= gst <= 1 + 1e-12

    return min(1.0, max(0.0, gst))


# Kiểm tra công thức
assert math.isclose(tinh_gst([0.5, 0.5]), 0)
assert math.isclose(tinh_gst([0, 1]), 1)
assert math.isclose(tinh_gst([0, 0]), 0)

assert math.isclose(
    tinh_gst([0.2, 0.8]),
    0.36,
    abs_tol=1e-12
)

assert math.isclose(
    tinh_gst([0.1, 0.3, 0.8]),
    tinh_gst([0.9, 0.7, 0.2]),
    abs_tol=1e-12
)


def doc_acount(f, allele_du_kien):
    cot = f.readline().lstrip("#").split()

    for dong in f:
        gia_tri = dong.split()

        assert len(gia_tri) == len(cot)

        r = dict(zip(cot, gia_tri))

        assert r["CHROM"] == str(nst)
        assert r["REF"] in {"A", "C", "G", "T"}
        assert r["ALT"] in {"A", "C", "G", "T"}
        assert r["REF"] != r["ALT"]

        alt = float(r["ALT1_CT"])
        tong = int(r["OBS_CT"])

        assert alt.is_integer()
        assert tong == allele_du_kien
        assert 0 <= alt <= tong

        khoa_snp = (
            r["CHROM"], r["ID"],
            r["REF"], r["ALT"]
        )

        yield khoa_snp, int(alt), tong


file_diem = dau_ra_gst / f"chr{nst}_fold{fold}_gst.csv"
file_tam = file_diem.with_name(file_diem.name + ".tmp")

ten_diem = ["GST_5", "GST_26"]

tong_diem = Counter()
phan_bo = {ten: Counter() for ten in ten_diem}
top = {ten: [] for ten in ten_diem}

so_snp = 0
so_snp_giu = 0

with ExitStack() as stack:
    f = stack.enter_context(
        file_toan_cuc.open(encoding="utf-8")
    )

    cac_nguon = [doc_acount(f, 2 * so_mau)]

    for file, n in zip(cac_file, so_allele_pop):
        f = stack.enter_context(
            file.open(encoding="utf-8")
        )

        cac_nguon.append(doc_acount(f, n))

    f_snp = stack.enter_context(
        file_snp.open(encoding="utf-8")
    )

    f_out = stack.enter_context(
        file_tam.open("w", encoding="utf-8", newline="")
    )

    writer = csv.writer(f_out)

    writer.writerow([
        "VariantID", "REF", "ALT", "MAC",
        "GST_5", "GST_26"
    ])

    for record in zip_longest(*cac_nguon):
        assert all(r is not None for r in record)

        khoa_snp, alt, tong = record[0]
        record_pop = record[1:]

        assert all(r[0] == khoa_snp for r in record_pop)
        assert sum(r[1] for r in record_pop) == alt
        assert sum(r[2] for r in record_pop) == tong

        so_snp += 1

        mac = min(alt, tong - alt)

        if mac < qc["MAC_toi_thieu"]:
            continue

        chrom, vid, ref, alt_allele = khoa_snp

        assert next(f_snp).strip() == vid

        alt_pop = [r[1] for r in record_pop]

        tan_so_26 = [
            a / n
            for a, n in zip(alt_pop, so_allele_pop)
        ]

        alt_sieu_pop = [0] * 5

        for i, a in zip(chi_so_sieu_pop, alt_pop):
            alt_sieu_pop[i] += a

        tan_so_5 = [
            a / n
            for a, n in zip(
                alt_sieu_pop, so_allele_sieu_pop
            )
        ]

        gst_5 = tinh_gst(tan_so_5)
        gst_26 = tinh_gst(tan_so_26)

        writer.writerow([
            vid, ref, alt_allele, mac,
            gst_5, gst_26
        ])

        for ten, diem in zip(
            ten_diem, [gst_5, gst_26]
        ):
            tong_diem[ten] += diem

            nhom = min(9, int(diem * 10))
            phan_bo[ten][nhom] += 1

            muc = (diem, vid)

            if len(top[ten]) < 10:
                heapq.heappush(top[ten], muc)
            elif muc > top[ten][0]:
                heapq.heapreplace(top[ten], muc)

        so_snp_giu += 1

    assert next(f_snp, None) is None

assert so_snp == cp_qc["So_SNP"]
assert so_snp_giu == cp_qc["So_SNP_giu"][str(fold)]

for ten in ten_diem:
    assert sum(phan_bo[ten].values()) == so_snp_giu

file_tam.replace(file_diem)

# Phân bố điểm GST
cac_dong = []

for i in range(10):
    khoang = f"{i / 10:.1f}-{(i + 1) / 10:.1f}"

    cac_dong.append([
        khoang,
        phan_bo["GST_5"][i],
        phan_bo["GST_26"][i]
    ])

file_phan_bo = (
    dau_ra_gst / f"chr{nst}_fold{fold}_phan_bo_gst.csv"
)

ghi_csv(
    file_phan_bo,
    ["Khoang_GST", "GST_5", "GST_26"],
    cac_dong
)

ghi_json(
    dau_ra_gst / f"chr{nst}_fold{fold}_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_ca_the": so_mau,
        "So_SNP_truoc_MAC": so_snp,
        "So_SNP_tinh_diem": so_snp_giu,
        "Phuong_phap": "Nei GST plug-in",
        "Trong_so_nhom": "Bang nhau",
        "Gop_superpopulation": "Cong allele count",
        "MAC_toi_thieu": qc["MAC_toi_thieu"],
        "GST_trung_binh": {
            ten: tong_diem[ten] / so_snp_giu
            for ten in ten_diem
        },
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_diem, file_phan_bo
        ])
    }
)

print("Số cá thể:", so_mau)
print("Số Population:", len(cac_pop))
print("Số Superpopulation:", len(cac_sieu_pop))
print("Số SNP trước MAC:", so_snp)
print("Số SNP tính GST:", so_snp_giu)

print("\nKhoang GST\tGST_5\tGST_26")

for dong in cac_dong:
    print(*dong, sep="\t")

for ten in ten_diem:
    print(f"\n{ten}")
    print("Mean:", tong_diem[ten] / so_snp_giu)

    for diem, vid in sorted(top[ten], reverse=True):
        print(vid, round(diem, 8), sep="\t")
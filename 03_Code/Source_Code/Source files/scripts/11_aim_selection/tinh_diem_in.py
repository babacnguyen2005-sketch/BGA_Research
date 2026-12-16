"""
Tính Informativeness for Assignment (In).

Công thức:

    p_i = ALT1_CT_i / OBS_CT_i

    p_tb = sum(p_i) / K

    H(p) = -p * ln(p) - (1 - p) * ln(1 - p)

    In = H(p_tb) - sum(H(p_i)) / K

Trong đó:
    K: Số Population hoặc Superpopulation.
    p_i: Tần suất ALT allele của nhóm i.
    p_tb: Tần suất allele trung bình giữa các nhóm.
    H(p): Shannon Entropy.
    In: Lượng thông tin về nguồn gốc quần thể.

Quy ước:
    0 * ln(0) = 0
    0 <= In <= ln(2)

    In = 0: Không có thông tin phân biệt nhóm.
    In càng cao: Allele càng có nhiều thông tin ancestry.

Phương pháp:
    - Rosenberg et al. (2003).
    - DOI: 10.1086/380416.
    - Logarithm tự nhiên, đơn vị nat.
    - Trọng số bằng nhau giữa các nhóm.
    - Gộp allele count khi tính AF của Superpopulation.
    - Chỉ sử dụng SNP đạt MAC >= 5.
    - Chỉ sử dụng Training của fold tương ứng.
"""

from pathlib import Path
from collections import Counter
from itertools import zip_longest
from contextlib import ExitStack
import csv
import math
import heapq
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

aim = goc / "data/processed/aim_selection"

thu_muc_pop = dau_ra / f"theo_population/chr{nst}_fold{fold}"
thu_muc_gst = aim / "gst"
dau_ra_in = aim / "in"

dau_ra_in.mkdir(parents=True, exist_ok=True)

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

file_cp_gst = thu_muc_gst / f"chr{nst}_fold{fold}_checkpoint.json"
cp_gst = doc_json(file_cp_gst)

assert cp_gst["NST"] == nst
assert cp_gst["Fold"] == fold
assert cp_gst["MAC_toi_thieu"] == qc["MAC_toi_thieu"]

# Kiểm tra nguồn dữ liệu của GST
hash_nguon = {}

for nhom in [
    "SHA256_nguon",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    for ten, ma_bam in cp_gst[nhom].items():
        if ten not in hash_nguon:
            hash_nguon[ten] = tinh_sha256(goc / ten)

        assert hash_nguon[ten] == ma_bam, ten


def kiem_tra_nguon(file):
    ten = file.relative_to(goc).as_posix()

    assert ten in hash_nguon, ten


file_cv = splits / "cv_folds.csv"
file_pop = thu_muc_pop / "tong_hop_maf_population.json"

file_gst = thu_muc_gst / f"chr{nst}_fold{fold}_gst.csv"

file_toan_cuc = dau_ra / f"chr{nst}_fold{fold}.acount"

for file in [
    file_cv, file_pop, file_gst, file_toan_cuc
]:
    kiem_tra_nguon(file)

assert hash_nguon[file_pop.relative_to(goc).as_posix()] == (
    qc["SHA256_bao_cao"][file_pop.relative_to(goc).as_posix()]
)

# Phân nhóm mẫu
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

assert so_mau == cp_gst["So_ca_the"]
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

cac_file = []

for pop in cac_pop:
    file = thu_muc_pop / f"{pop}.acount"

    kiem_tra_nguon(file)

    cac_file.append(file)


def entropy(p):
    assert 0 <= p <= 1

    if p == 0 or p == 1:
        return 0.0

    return -p * math.log(p) - (1 - p) * math.log1p(-p)


def tinh_in(tan_so):
    k = len(tan_so)
    p_tb = math.fsum(tan_so) / k

    h_tb = entropy(p_tb)

    h_nhom = math.fsum(
        entropy(p) for p in tan_so
    ) / k

    diem = h_tb - h_nhom

    assert -1e-12 <= diem <= math.log(2) + 1e-12

    return min(math.log(2), max(0.0, diem))


# Kiểm tra công thức
assert abs(tinh_in([0.5, 0.5])) < 1e-12
assert abs(tinh_in([0, 0])) < 1e-12
assert abs(tinh_in([1, 1])) < 1e-12

assert math.isclose(
    tinh_in([0, 1]),
    math.log(2),
    abs_tol=1e-12
)

assert math.isclose(
    tinh_in([0.2, 0.8]),
    0.1927447570217575,
    abs_tol=1e-12
)

assert math.isclose(
    tinh_in([0.1, 0.3, 0.8]),
    tinh_in([0.9, 0.7, 0.2]),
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


file_diem = dau_ra_in / f"chr{nst}_fold{fold}_in.csv"
file_tam = file_diem.with_name(file_diem.name + ".tmp")

ten_diem = ["In_5", "In_26"]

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

    f_gst = stack.enter_context(
        file_gst.open(encoding="utf-8", newline="")
    )

    doc_gst = csv.DictReader(f_gst)

    f_out = stack.enter_context(
        file_tam.open("w", encoding="utf-8", newline="")
    )

    writer = csv.writer(f_out)

    writer.writerow([
        "VariantID", "REF", "ALT", "MAC",
        "In_5", "In_26"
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

        # Đối chiếu SNP với bảng GST
        r_gst = next(doc_gst)

        assert r_gst["VariantID"] == vid
        assert r_gst["REF"] == ref
        assert r_gst["ALT"] == alt_allele
        assert int(r_gst["MAC"]) == mac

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

        in_5 = tinh_in(tan_so_5)
        in_26 = tinh_in(tan_so_26)

        writer.writerow([
            vid, ref, alt_allele, mac,
            in_5, in_26
        ])

        for ten, diem in zip(
            ten_diem, [in_5, in_26]
        ):
            tong_diem[ten] += diem

            nhom = min(13, int(diem * 20))
            phan_bo[ten][nhom] += 1

            muc = (diem, vid)

            if len(top[ten]) < 10:
                heapq.heappush(top[ten], muc)
            elif muc > top[ten][0]:
                heapq.heapreplace(top[ten], muc)

        so_snp_giu += 1

    assert next(doc_gst, None) is None

assert so_snp == cp_gst["So_SNP_truoc_MAC"]
assert so_snp_giu == cp_gst["So_SNP_tinh_diem"]

for ten in ten_diem:
    assert sum(phan_bo[ten].values()) == so_snp_giu

file_tam.replace(file_diem)

# Phân bố điểm In
cac_dong = []

for i in range(14):
    can_duoi = i / 20
    can_tren = (i + 1) / 20

    khoang = f"{can_duoi:.2f}-{can_tren:.2f}"

    cac_dong.append([
        khoang,
        phan_bo["In_5"][i],
        phan_bo["In_26"][i]
    ])

file_phan_bo = (
    dau_ra_in / f"chr{nst}_fold{fold}_phan_bo_in.csv"
)

ghi_csv(
    file_phan_bo,
    ["Khoang_In", "In_5", "In_26"],
    cac_dong
)

hash_nguon.update(
    bam_cac_file([file_cp_gst, file_khoa])
)

ghi_json(
    dau_ra_in / f"chr{nst}_fold{fold}_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_ca_the": so_mau,
        "So_SNP_truoc_MAC": so_snp,
        "So_SNP_tinh_diem": so_snp_giu,
        "Phuong_phap": "Rosenberg 2003",
        "DOI": "10.1086/380416",
        "Don_vi": "nat",
        "Trong_so_nhom": "Bang nhau",
        "Gop_superpopulation": "Cong allele count",
        "MAC_toi_thieu": qc["MAC_toi_thieu"],
        "In_trung_binh": {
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
print("Số SNP tính In:", so_snp_giu)

print("\nKhoang In\tIn_5\tIn_26")

for dong in cac_dong:
    print(*dong, sep="\t")

for ten in ten_diem:
    print(f"\n{ten}")
    print("Mean:", tong_diem[ten] / so_snp_giu)

    for diem, vid in sorted(top[ten], reverse=True):
        print(vid, round(diem, 8), sep="\t")
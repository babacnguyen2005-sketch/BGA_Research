"""
Tính Mutual Information (MI) giữa genotype và nhãn Population.

Công thức tổng quát:

    MI(X; Y) = sum(p(x, y) * ln(p(x, y) / (p(x) * p(y))))

Với trọng số bằng nhau giữa K nhóm:

    q_ig = n_ig / N_i

    q_tb_g = sum(q_ig) / K

    H(q) = -sum(q_g * ln(q_g))

    MI = H(q_tb) - sum(H(q_i)) / K

Trong đó:
    X: Genotype 0, 1, 2.
    Y: Population hoặc Superpopulation.
    K: Số nhóm.
    N_i: Số cá thể thuộc nhóm i.
    n_ig: Số cá thể có genotype g trong nhóm i.
    q_ig: Tần suất genotype g trong nhóm i.
    q_tb_g: Tần suất genotype trung bình giữa các nhóm.
    H(q): Shannon Entropy.

Kiểm tra genotype count:

    N = n00 + n01 + n11

    ALT_CT = n01 + 2 * n11

    REF_CT = 2 * n00 + n01

Quy ước:
    0 * ln(0) = 0
    0 <= MI <= ln(3)

    MI = 0: Genotype không chứa thông tin phân biệt nhóm.
    MI càng cao: Genotype càng có nhiều thông tin phân loại.

Phương pháp:
    - MI dạng plug-in, đơn vị nat.
    - Trọng số bằng nhau giữa các nhóm.
    - Gộp genotype count khi tính MI theo Superpopulation.
    - Chỉ sử dụng SNP đạt MAC >= 5.
    - Chỉ sử dụng Training của fold tương ứng.
    - Không sử dụng Validation và Test để tính điểm.
"""

from pathlib import Path
from collections import Counter
from itertools import zip_longest
from contextlib import ExitStack
import csv
import math
import heapq
import subprocess
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, splits, dau_ra, genome, plink,
    doc_json, ghi_json, ghi_csv,
    tinh_sha256, bam_cac_file
)

nst = 22
fold = 1

aim = goc / "data/processed/aim_selection"

thu_muc_pop = dau_ra / f"theo_population/chr{nst}_fold{fold}"
thu_muc_count = aim / f"genotype_counts/chr{nst}_fold{fold}"

dau_ra_mi = aim / "mi"

thu_muc_count.mkdir(parents=True, exist_ok=True)
dau_ra_mi.mkdir(parents=True, exist_ok=True)

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

file_cp_in = aim / "in" / f"chr{nst}_fold{fold}_checkpoint.json"
cp_in = doc_json(file_cp_in)

assert cp_in["NST"] == nst
assert cp_in["Fold"] == fold
assert cp_in["MAC_toi_thieu"] == qc["MAC_toi_thieu"]

hash_nguon = {}


def kiem_tra_hash(ds):
    for ten, ma_bam in ds.items():
        if ten not in hash_nguon:
            hash_nguon[ten] = tinh_sha256(goc / ten)

        assert hash_nguon[ten] == ma_bam, ten


def kiem_tra_file(file):
    ten = file.relative_to(goc).as_posix()

    assert ten in hash_nguon, ten


# Kiểm tra nguồn dữ liệu từ bước In
for nhom in [
    "SHA256_nguon",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    kiem_tra_hash(cp_in[nhom])

file_cv = splits / "cv_folds.csv"

file_gst = aim / "gst" / f"chr{nst}_fold{fold}_gst.csv"
file_in = aim / "in" / f"chr{nst}_fold{fold}_in.csv"

file_snp = (
    dau_ra / "mac5_khao_sat"
    / f"chr{nst}_fold{fold}_mac5.txt"
)

for file in [
    file_cv, file_gst, file_in,
    file_snp, file_khoa
]:
    kiem_tra_file(file)

file_cp_mac = dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
kiem_tra_file(file_cp_mac)

cp_mac = doc_json(file_cp_mac)

assert cp_mac["NST"] == nst
assert cp_mac["Fold"] == fold

kiem_tra_hash(cp_mac["SHA256_dau_vao"])
kiem_tra_hash(cp_mac["SHA256_dau_ra"])

pfile = genome / f"chr{nst}_train_gon"

cac_file_genome = [
    pfile.with_suffix(duoi)
    for duoi in [".pgen", ".pvar", ".psam"]
]

for file in [*cac_file_genome, plink]:
    kiem_tra_file(file)

so_snp_du_kien = cp_in["So_SNP_tinh_diem"]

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

assert so_mau == cp_in["So_ca_the"]
assert len(cac_pop) == 26
assert len(cac_sieu_pop) == 5

chi_so_sieu_pop = [
    cac_sieu_pop.index(pop_sieu_pop[pop])
    for pop in cac_pop
]


def doc_gcount(file, so_ca_the):
    with file.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        assert cot == [
            "CHROM", "ID", "REF", "ALT",
            "HOM_REF_CT", "HET_REF_ALT1_CT",
            "HOM_ALT1_CT", "MISSING_CT", "OBS_CT"
        ]

        for dong in f:
            gia_tri = dong.split()

            assert len(gia_tri) == 9

            chrom, vid, ref, alt = gia_tri[:4]

            n00, n01, n11, missing, obs = map(
                int, gia_tri[4:]
            )

            assert chrom == str(nst)
            assert ref in {"A", "C", "G", "T"}
            assert alt in {"A", "C", "G", "T"}
            assert ref != alt

            assert min(n00, n01, n11) >= 0
            assert missing == 0
            assert obs == so_ca_the
            assert n00 + n01 + n11 == obs

            yield (
                (chrom, vid, ref, alt),
                (n00, n01, n11)
            )


def doc_acount(file, so_ca_the):
    with (
        file.open(encoding="utf-8") as f,
        file_snp.open(encoding="utf-8") as f_snp
    ):
        cot = f.readline().lstrip("#").split()

        snp_can_lay = next(f_snp, "").strip()

        so_dong = 0
        so_giu = 0

        for dong in f:
            gia_tri = dong.split()

            assert len(gia_tri) == len(cot)

            r = dict(zip(cot, gia_tri))
            so_dong += 1

            if r["ID"] != snp_can_lay:
                continue

            alt = float(r["ALT1_CT"])
            obs = int(r["OBS_CT"])

            assert alt.is_integer()
            assert obs == 2 * so_ca_the
            assert 0 <= alt <= obs

            khoa_snp = (
                r["CHROM"], r["ID"],
                r["REF"], r["ALT"]
            )

            so_giu += 1
            snp_can_lay = next(f_snp, "").strip()

            yield khoa_snp, int(alt), obs

        assert not snp_can_lay
        assert so_dong == cp_in["So_SNP_truoc_MAC"]
        assert so_giu == so_snp_du_kien


def kiem_tra_genotype(file_gcount, file_acount, so_ca_the):
    so_snp = 0

    cac_nguon = zip_longest(
        doc_gcount(file_gcount, so_ca_the),
        doc_acount(file_acount, so_ca_the)
    )

    for genotype, allele in cac_nguon:
        assert genotype is not None
        assert allele is not None

        khoa_gt, (n00, n01, n11) = genotype
        khoa_ac, alt, obs = allele

        assert khoa_gt == khoa_ac
        assert n01 + 2 * n11 == alt
        assert 2 * n00 + n01 == obs - alt

        so_snp += 1

    assert so_snp == so_snp_du_kien

    return so_snp


def tao_genotype_count(pop):
    file_keep = thu_muc_pop / f"{pop}.keep"
    file_acount = thu_muc_pop / f"{pop}.acount"

    file_gcount = thu_muc_count / f"{pop}.gcount"
    file_cp = thu_muc_count / f"{pop}_checkpoint.json"

    kiem_tra_file(file_keep)
    kiem_tra_file(file_acount)

    so_ca_the = len(mau_theo_pop[pop])

    with file_keep.open(encoding="utf-8") as f:
        assert f.readline().split() == ["#FID", "IID"]

        ds = [dong.split() for dong in f if dong.strip()]

    assert all(fid == iid for fid, iid in ds)
    assert len(ds) == so_ca_the
    assert {iid for fid, iid in ds} == mau_theo_pop[pop]

    cac_nguon = [
        *cac_file_genome,
        plink, file_keep,
        file_acount, file_snp,
        file_cv
    ]

    sha_nguon = {
        p.relative_to(goc).as_posix():
            hash_nguon[p.relative_to(goc).as_posix()]
        for p in cac_nguon
    }

    sha_script = bam_cac_file([Path(__file__).resolve()])

    lenh = [
        str(plink),
        "--pfile", str(pfile),
        "--keep", str(file_keep),
        "--extract", str(file_snp),
        "--geno-counts",
        "cols=chrom,ref,alt,homref,refalt1,homalt1,missing,nobs",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(thu_muc_count / pop)
    ]

    if file_cp.exists():
        d = doc_json(file_cp)

        assert d["Population"] == pop
        assert d["NST"] == nst
        assert d["Fold"] == fold
        assert d["So_ca_the"] == so_ca_the
        assert d["So_SNP"] == so_snp_du_kien
        assert d["Lenh"] == lenh
        assert d["SHA256_nguon"] == sha_nguon
        assert d["SHA256_script"] == sha_script

        assert d["SHA256_dau_ra"] == (
            bam_cac_file([file_gcount])
        )

        return file_gcount, file_cp

    subprocess.run(lenh, check=True)

    so_snp = kiem_tra_genotype(
        file_gcount, file_acount, so_ca_the
    )

    ghi_json(file_cp, {
        "Population": pop,
        "NST": nst,
        "Fold": fold,
        "So_ca_the": so_ca_the,
        "So_SNP": so_snp,
        "Lenh": lenh,
        "SHA256_nguon": sha_nguon,
        "SHA256_script": sha_script,
        "SHA256_dau_ra": bam_cac_file([file_gcount])
    })

    return file_gcount, file_cp


def entropy(tan_so):
    return -math.fsum(
        p * math.log(p)
        for p in tan_so
        if p > 0
    )


def tinh_mi(genotype_count):
    k = len(genotype_count)

    tan_so = []

    for dem in genotype_count:
        tong = sum(dem)

        assert tong > 0
        assert all(n >= 0 for n in dem)

        tan_so.append([n / tong for n in dem])

    tan_so_tb = [
        math.fsum(q[g] for q in tan_so) / k
        for g in range(3)
    ]

    h_tb = entropy(tan_so_tb)

    h_nhom = math.fsum(
        entropy(q) for q in tan_so
    ) / k

    mi = h_tb - h_nhom

    assert -1e-12 <= mi <= math.log(3) + 1e-12

    return min(math.log(3), max(0.0, mi))


# Kiểm tra công thức MI
assert abs(tinh_mi([
    [25, 50, 25],
    [25, 50, 25]
])) < 1e-12

assert math.isclose(
    tinh_mi([[50, 0, 50], [0, 100, 0]]),
    math.log(2),
    abs_tol=1e-12
)

assert math.isclose(
    tinh_mi([
        [100, 0, 0],
        [0, 100, 0],
        [0, 0, 100]
    ]),
    math.log(3),
    abs_tol=1e-12
)

# Đảo REF và ALT
assert math.isclose(
    tinh_mi([[10, 20, 30], [40, 20, 10]]),
    tinh_mi([[30, 20, 10], [10, 20, 40]]),
    abs_tol=1e-12
)

# Tạo genotype count của 26 Population
cac_file = []
cac_checkpoint = []

for pop in cac_pop:
    file, cp = tao_genotype_count(pop)

    cac_file.append(file)
    cac_checkpoint.append(cp)

file_diem = dau_ra_mi / f"chr{nst}_fold{fold}_mi.csv"
file_tam = file_diem.with_name(file_diem.name + ".tmp")

ten_diem = ["MI_5", "MI_26"]

tong_diem = Counter()
phan_bo = {ten: Counter() for ten in ten_diem}
top = {ten: [] for ten in ten_diem}

so_snp = 0

with ExitStack() as stack:
    f_gst = stack.enter_context(
        file_gst.open(encoding="utf-8", newline="")
    )

    f_in = stack.enter_context(
        file_in.open(encoding="utf-8", newline="")
    )

    doc_gst = csv.DictReader(f_gst)
    doc_in = csv.DictReader(f_in)

    cac_nguon = [
        doc_gcount(file, len(mau_theo_pop[pop]))
        for pop, file in zip(cac_pop, cac_file)
    ]

    f_out = stack.enter_context(
        file_tam.open("w", encoding="utf-8", newline="")
    )

    writer = csv.writer(f_out)

    writer.writerow([
        "VariantID", "REF", "ALT", "MAC",
        "MI_5", "MI_26"
    ])

    for record in zip_longest(
        doc_gst, doc_in, *cac_nguon
    ):
        assert all(r is not None for r in record)

        r_gst, r_in = record[:2]
        record_pop = record[2:]

        khoa_snp = record_pop[0][0]

        assert all(r[0] == khoa_snp for r in record_pop)

        chrom, vid, ref, alt = khoa_snp

        for r in [r_gst, r_in]:
            assert r["VariantID"] == vid
            assert r["REF"] == ref
            assert r["ALT"] == alt

        genotype_26 = [r[1] for r in record_pop]

        assert sum(
            sum(dem) for dem in genotype_26
        ) == so_mau

        alt_count = sum(
            dem[1] + 2 * dem[2]
            for dem in genotype_26
        )

        mac = min(
            alt_count,
            2 * so_mau - alt_count
        )

        assert mac >= qc["MAC_toi_thieu"]
        assert mac == int(r_gst["MAC"])
        assert mac == int(r_in["MAC"])

        genotype_5 = [[0, 0, 0] for _ in range(5)]

        for i, dem in zip(
            chi_so_sieu_pop, genotype_26
        ):
            for g in range(3):
                genotype_5[i][g] += dem[g]

        mi_5 = tinh_mi(genotype_5)
        mi_26 = tinh_mi(genotype_26)

        # Genotype chứa ít nhất lượng thông tin của allele
        assert mi_5 + 1e-12 >= float(r_in["In_5"])
        assert mi_26 + 1e-12 >= float(r_in["In_26"])

        writer.writerow([
            vid, ref, alt, mac,
            mi_5, mi_26
        ])

        for ten, diem in zip(
            ten_diem, [mi_5, mi_26]
        ):
            tong_diem[ten] += diem

            nhom = min(10, int(diem * 10))
            phan_bo[ten][nhom] += 1

            muc = (diem, vid)

            if len(top[ten]) < 10:
                heapq.heappush(top[ten], muc)
            elif muc > top[ten][0]:
                heapq.heapreplace(top[ten], muc)

        so_snp += 1

assert so_snp == so_snp_du_kien

for ten in ten_diem:
    assert sum(phan_bo[ten].values()) == so_snp

file_tam.replace(file_diem)

# Phân bố MI
cac_dong = []

for i in range(11):
    cac_dong.append([
        f"{i / 10:.1f}-{(i + 1) / 10:.1f}",
        phan_bo["MI_5"][i],
        phan_bo["MI_26"][i]
    ])

file_phan_bo = (
    dau_ra_mi / f"chr{nst}_fold{fold}_phan_bo_mi.csv"
)

ghi_csv(
    file_phan_bo,
    ["Khoang_MI", "MI_5", "MI_26"],
    cac_dong
)

hash_nguon.update(
    bam_cac_file([
        file_cp_in,
        *cac_checkpoint
    ])
)

ghi_json(
    dau_ra_mi / f"chr{nst}_fold{fold}_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_ca_the": so_mau,
        "So_Population": len(cac_pop),
        "So_Superpopulation": len(cac_sieu_pop),
        "So_SNP_tinh_diem": so_snp,
        "Phuong_phap": "Genotype MI plug-in",
        "Don_vi": "nat",
        "Trong_so_nhom": "Bang nhau",
        "Gop_superpopulation": "Cong genotype count",
        "MAC_toi_thieu": qc["MAC_toi_thieu"],
        "Kiem_tra_MI_ge_In": True,
        "MI_trung_binh": {
            ten: tong_diem[ten] / so_snp
            for ten in ten_diem
        },
        "SHA256_nguon": hash_nguon,
        "SHA256_genotype_count": bam_cac_file(cac_file),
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
print("Số SNP tính MI:", so_snp)

print("\nKhoang MI\tMI_5\tMI_26")

for dong in cac_dong:
    print(*dong, sep="\t")

for ten in ten_diem:
    print(f"\n{ten}")
    print("Mean:", tong_diem[ten] / so_snp)

    for diem, vid in sorted(top[ten], reverse=True):
        print(vid, round(diem, 8), sep="\t")
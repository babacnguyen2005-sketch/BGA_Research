from pathlib import Path
from collections import Counter
from itertools import zip_longest, combinations
from contextlib import ExitStack
import sys

from kiem_tra_maf_mac import (
    goc, dau_ra, splits,
    chuan_bi, xu_ly_nst,
    doc_json, ghi_json, ghi_csv,
    tinh_sha256, bam_cac_file
)

nguong_mac = 5
cac_fold = range(1, 6)

thu_muc = dau_ra / "mac5_khao_sat"
thu_muc.mkdir(parents=True, exist_ok=True)

tham_so = sys.argv[1] if len(sys.argv) > 1 else "22"

if tham_so == "all":
    cac_nst = list(range(1, 23))
else:
    cac_nst = [int(tham_so)]

assert all(1 <= nst <= 22 for nst in cac_nst)

# Kiểm tra Training và Test
cau_hinh_split = doc_json(splits / "cau_hinh_split.json")

for ten in ["train_samples.txt", "test_samples.txt"]:
    assert tinh_sha256(splits / ten) == (
        cau_hinh_split["SHA256_file_dau_ra"][ten]
    )

train = set(
    (splits / "train_samples.txt").read_text().splitlines()
)

test = set(
    (splits / "test_samples.txt").read_text().splitlines()
)

assert len(train) == 2561
assert len(test) == 641
assert not train & test

cau_hinh = {}
tong_hop_fold = {}

for fold in cac_fold:
    cau_hinh[fold] = chuan_bi(fold)

    file_tong_hop = (
        dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
    )

    d = doc_json(file_tong_hop)

    assert d["Fold"] == fold
    assert d["So_NST"] == 22
    assert d["Tong_SNP"] == 60349444
    assert d["So_ca_the"] == cau_hinh[fold]["So_ca_the"]
    assert d["So_allele"] == cau_hinh[fold]["So_allele"]

    assert d["SHA256_dau_vao_chung"] == (
        cau_hinh[fold]["SHA256_chung"]
    )

    for nhom in [
        "SHA256_phan_bo_NST",
        "SHA256_checkpoint_NST",
        "SHA256_dau_ra"
    ]:
        for ten, ma_bam in d[nhom].items():
            assert tinh_sha256(goc / ten) == ma_bam

    with cau_hinh[fold]["File_keep"].open() as f:
        assert f.readline().split() == ["#FID", "IID"]
        mau = [dong.split() for dong in f if dong.strip()]

    assert all(fid == iid for fid, iid in mau)
    assert len(mau) == cau_hinh[fold]["So_ca_the"]
    assert len({iid for fid, iid in mau}) == len(mau)
    assert {iid for fid, iid in mau} <= train

    tong_hop_fold[fold] = d


def doc_acount(file, so_allele, nst):
    with file.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        for dong in f:
            gia_tri = dong.split()
            assert len(gia_tri) == len(cot)

            r = dict(zip(cot, gia_tri))

            assert r["CHROM"] == str(nst)

            alt = float(r["ALT1_CT"])
            tong = int(r["OBS_CT"])

            assert alt.is_integer()
            assert tong == so_allele
            assert 0 <= alt <= tong

            alt = int(alt)
            mac = min(alt, tong - alt)

            khoa = (
                r["CHROM"], r["ID"],
                r["REF"], r["ALT"]
            )

            yield khoa, mac


def dem_snp_fold(dem, fold):
    return sum(
        n for ma, n in dem.items()
        if ma & (1 << (fold - 1))
    )


def xu_ly(nst):
    cac_file = []
    hash_nguon = {}
    so_snp_giu_du_kien = {}

    so_snp = None

    for fold in cac_fold:
        file_checkpoint = (
            dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
        )

        assert file_checkpoint.exists()

        ten = file_checkpoint.relative_to(goc).as_posix()

        assert tinh_sha256(file_checkpoint) == (
            tong_hop_fold[fold]["SHA256_checkpoint_NST"][ten]
        )

        phan_bo, cp = xu_ly_nst(nst, cau_hinh[fold])

        if so_snp is None:
            so_snp = cp["So_SNP"]

        assert cp["So_SNP"] == so_snp

        so_snp_giu_du_kien[fold] = sum(
            n for mac, n in phan_bo.items()
            if mac >= nguong_mac
        )

        file_acount = dau_ra / f"chr{nst}_fold{fold}.acount"

        cac_file.append(file_acount)
        hash_nguon.update(bam_cac_file([file_checkpoint]))

    hash_nguon.update(
        bam_cac_file([Path(__file__).resolve()])
    )

    file_giu = [
        thu_muc / f"chr{nst}_fold{fold}_mac5.txt"
        for fold in cac_fold
    ]

    file_cp = thu_muc / f"chr{nst}_checkpoint.json"

    # Tái sử dụng kết quả đã kiểm chứng
    if file_cp.exists():
        d = doc_json(file_cp)

        assert d["NST"] == nst
        assert d["Nguong_MAC"] == nguong_mac
        assert d["SHA256_nguon"] == hash_nguon
        assert d["SHA256_dau_ra"] == bam_cac_file(file_giu)

        dem = Counter({
            int(ma): n
            for ma, n in d["Phan_bo_ma"].items()
        })

        assert all(0 <= ma < 32 and n >= 0
                   for ma, n in dem.items())

        assert sum(dem.values()) == so_snp

        for fold in cac_fold:
            assert dem_snp_fold(dem, fold) == (
                so_snp_giu_du_kien[fold]
            )

        return dem, file_cp

    cac_nguon = [
        doc_acount(
            file,
            cau_hinh[fold]["So_allele"],
            nst
        )
        for fold, file in zip(cac_fold, cac_file)
    ]

    file_tam = [
        p.with_name(p.name + ".tmp")
        for p in file_giu
    ]

    dem = Counter()

    with ExitStack() as stack:
        cac_f = [
            stack.enter_context(
                p.open("w", encoding="utf-8")
            )
            for p in file_tam
        ]

        for record in zip_longest(*cac_nguon):
            assert all(r is not None for r in record)

            khoa = record[0][0]

            assert all(r[0] == khoa for r in record)

            vid = khoa[1]
            ma = 0

            for i, (_, mac) in enumerate(record):
                if mac >= nguong_mac:
                    ma |= 1 << i
                    cac_f[i].write(vid + "\n")

            dem[ma] += 1

    assert sum(dem.values()) == so_snp

    for fold in cac_fold:
        assert dem_snp_fold(dem, fold) == (
            so_snp_giu_du_kien[fold]
        )

    # Kiểm tra số dòng trước khi lưu chính thức
    for fold, file in zip(cac_fold, file_tam):
        with file.open(encoding="utf-8") as f:
            so_dong = sum(1 for dong in f if dong.strip())

        assert so_dong == so_snp_giu_du_kien[fold]

    for tam, dich in zip(file_tam, file_giu):
        tam.replace(dich)

    ghi_json(file_cp, {
        "NST": nst,
        "Nguong_MAC": nguong_mac,
        "So_SNP": so_snp,
        "So_SNP_giu": so_snp_giu_du_kien,
        "Phan_bo_ma": dict(dem),
        "SHA256_nguon": hash_nguon,
        "SHA256_dau_ra": bam_cac_file(file_giu)
    })

    return dem, file_cp


phan_bo = Counter()
cac_checkpoint = []

for nst in cac_nst:
    dem, file_cp = xu_ly(nst)

    phan_bo.update(dem)
    cac_checkpoint.append(file_cp)

    print(
        "chr" + str(nst),
        *[dem_snp_fold(dem, fold) for fold in cac_fold],
        sep="\t"
    )

tong_snp = sum(phan_bo.values())

if tham_so == "all":
    assert tong_snp == 60349444

    for fold in cac_fold:
        assert dem_snp_fold(phan_bo, fold) == (
            tong_hop_fold[fold]["So_SNP_theo_MAC"]["5"]
        )

# Số fold mà mỗi SNP vượt qua QC
dem_so_fold = Counter()

for ma, n in phan_bo.items():
    dem_so_fold[ma.bit_count()] += n

assert sum(dem_so_fold.values()) == tong_snp

assert sum(
    k * n for k, n in dem_so_fold.items()
) == sum(
    dem_snp_fold(phan_bo, fold)
    for fold in cac_fold
)

# Jaccard giữa từng cặp fold
bao_cao_jaccard = []

for a, b in combinations(cac_fold, 2):
    so_a = dem_snp_fold(phan_bo, a)
    so_b = dem_snp_fold(phan_bo, b)

    giao = sum(
        n for ma, n in phan_bo.items()
        if ma & (1 << (a - 1))
        and ma & (1 << (b - 1))
    )

    hop = so_a + so_b - giao

    assert 0 <= giao <= min(so_a, so_b)
    assert hop <= tong_snp

    jaccard = giao / hop if hop else 1.0

    bao_cao_jaccard.append([
        a, b, so_a, so_b,
        giao, hop, jaccard
    ])

assert len(bao_cao_jaccard) == 10

ten = "genome" if tham_so == "all" else f"chr{cac_nst[0]}"

file_jaccard = thu_muc / f"jaccard_{ten}.csv"
file_do_on_dinh = thu_muc / f"do_on_dinh_{ten}.csv"

ghi_csv(
    file_jaccard,
    [
        "Fold_A", "Fold_B",
        "So_SNP_A", "So_SNP_B",
        "Giao", "Hop", "Jaccard"
    ],
    bao_cao_jaccard
)

ghi_csv(
    file_do_on_dinh,
    ["So_fold_vuot_QC", "So_SNP"],
    [[k, dem_so_fold[k]] for k in range(6)]
)

ghi_json(thu_muc / f"tong_hop_{ten}.json", {
    "Trang_thai": "DA_KIEM_CHUNG",
    "Nguong_MAC": nguong_mac,
    "So_NST": len(cac_nst),
    "Tong_SNP": tong_snp,
    "So_SNP_giu_theo_fold": {
        str(fold): dem_snp_fold(phan_bo, fold)
        for fold in cac_fold
    },
    "So_SNP_theo_so_fold": {
        str(k): dem_so_fold[k]
        for k in range(6)
    },
    "SHA256_checkpoint": bam_cac_file(cac_checkpoint),
    "SHA256_dau_ra": bam_cac_file([
        file_jaccard, file_do_on_dinh
    ])
})

print("\nTổng SNP:", tong_snp)

print("\nSo fold vuot QC\tSo SNP")

for k in range(6):
    print(k, dem_so_fold[k], sep="\t")

print("\nFold A\tFold B\tGiao\tHop\tJaccard (%)")

for a, b, so_a, so_b, giao, hop, j in bao_cao_jaccard:
    print(a, b, giao, hop, round(100 * j, 4), sep="\t")
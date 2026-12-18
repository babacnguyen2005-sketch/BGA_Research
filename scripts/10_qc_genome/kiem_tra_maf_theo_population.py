from pathlib import Path
from collections import Counter, defaultdict
from itertools import zip_longest
import subprocess
import csv
import sys

from kiem_tra_maf_mac import (
    genome, splits, dau_ra, plink,
    chuan_bi, xu_ly_nst, doc_json,
    bam_cac_file, ghi_csv, ghi_json,
    tinh_sha256
)

nst = int(sys.argv[1]) if len(sys.argv) > 1 else 22
fold = int(sys.argv[2]) if len(sys.argv) > 2 else 1

cau_hinh = chuan_bi(fold)
phan_bo, checkpoint = xu_ly_nst(nst, cau_hinh)

thu_muc = dau_ra / "theo_population" / f"chr{nst}_fold{fold}"
thu_muc.mkdir(parents=True, exist_ok=True)

prefix = genome / f"chr{nst}_train_gon"
file_toan_cuc = dau_ra / f"chr{nst}_fold{fold}.acount"

so_snp = checkpoint["So_SNP"]
so_allele = cau_hinh["So_allele"]

hash_script = tinh_sha256(Path(__file__).resolve())

# Phân nhóm Population và gia đình
theo_pop = defaultdict(list)
nhom_gia_dinh = defaultdict(set)
theo_gia_dinh = defaultdict(list)
pop_cua_mau = {}

with (splits / "cv_folds.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    for r in csv.DictReader(f):
        if int(r["CV_Fold"]) == fold:
            continue

        pop = r["Population"]
        mau = r["SampleID"]
        gia_dinh = r["FamilyGroupFinal"]

        assert gia_dinh
        assert mau not in pop_cua_mau

        theo_pop[pop].append(mau)
        nhom_gia_dinh[pop].add(gia_dinh)
        theo_gia_dinh[gia_dinh].append(mau)
        pop_cua_mau[mau] = pop

assert len(theo_pop) == 26
assert len(pop_cua_mau) == cau_hinh["So_ca_the"]
assert sum(map(len, theo_gia_dinh.values())) == len(pop_cua_mau)

cac_pop = sorted(theo_pop)

# Chọn một cá thể đại diện mỗi nhóm gia đình
dai_dien = sorted(
    min(ds) for ds in theo_gia_dinh.values()
)

assert len(dai_dien) == len(theo_gia_dinh)
assert len(dai_dien) == len(set(dai_dien))
assert set(dai_dien) <= set(pop_cua_mau)

dem_dai_dien_pop = Counter(
    pop_cua_mau[mau] for mau in dai_dien
)

hash_nguon = {
    **checkpoint["SHA256_dau_vao"],
    **checkpoint["SHA256_dau_ra"]
}


def tinh_allele_count(ten, mau):
    file_keep = thu_muc / f"{ten}.keep"
    out = thu_muc / ten
    file_acount = out.with_suffix(".acount")
    file_checkpoint = thu_muc / f"{ten}_checkpoint.json"

    noi_dung = (
        "#FID\tIID\n"
        + "".join(f"{iid}\t{iid}\n" for iid in sorted(mau))
    ).encode("utf-8")

    if (
        not file_keep.exists()
        or file_keep.read_bytes() != noi_dung
    ):
        tam = file_keep.with_name(file_keep.name + ".tmp")
        tam.write_bytes(noi_dung)
        tam.replace(file_keep)

    hash_dau_vao = {
        **checkpoint["SHA256_dau_vao"],
        **bam_cac_file([file_keep])
    }

    lenh = [
        str(plink),
        "--pfile", str(prefix),
        "--keep", str(file_keep),
        "--exclude", str(cau_hinh["File_loai"]),
        "--freq", "counts",
        "cols=chrom,ref,alt,alt1freq,nobs",
        "--nonfounders",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(out)
    ]

    # Tái sử dụng nếu nguồn, lệnh và kết quả đều khớp
    if file_checkpoint.exists() and file_acount.exists():
        d = doc_json(file_checkpoint)

        hop_le = (
            d.get("Ten") == ten
            and d.get("So_ca_the") == len(mau)
            and d.get("Lenh") == lenh
            and d.get("SHA256_dau_vao") == hash_dau_vao
            and d.get("SHA256_dau_ra") == bam_cac_file([file_acount])
        )

        if hop_le:
            return file_acount, file_checkpoint

    subprocess.run(lenh, check=True)

    ghi_json(file_checkpoint, {
        "Ten": ten,
        "So_ca_the": len(mau),
        "So_allele": 2 * len(mau),
        "Lenh": lenh,
        "SHA256_script_tao": hash_script,
        "SHA256_dau_vao": hash_dau_vao,
        "SHA256_dau_ra": bam_cac_file([file_acount])
    })

    return file_acount, file_checkpoint


# Allele count của 26 Population
cac_file_pop = []
cac_checkpoint = []

for pop in cac_pop:
    file, cp = tinh_allele_count(pop, theo_pop[pop])
    cac_file_pop.append(file)
    cac_checkpoint.append(cp)

# Allele count của tập đại diện gia đình
file_dai_dien, cp_dai_dien = tinh_allele_count(
    "dai_dien_gia_dinh", dai_dien
)

cac_checkpoint.append(cp_dai_dien)


def doc_acount(file, allele_du_kien):
    with file.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        for dong in f:
            gia_tri = dong.split()
            assert len(gia_tri) == len(cot)

            r = dict(zip(cot, gia_tri))

            khoa = (
                r["CHROM"], r["ID"],
                r["REF"], r["ALT"]
            )

            assert khoa[0] == str(nst)
            assert r["REF"] in {"A", "C", "G", "T"}
            assert r["ALT"] in {"A", "C", "G", "T"}
            assert r["REF"] != r["ALT"]

            alt = float(r["ALT1_CT"])
            tong = int(r["OBS_CT"])

            assert alt.is_integer()
            assert tong == allele_du_kien
            assert 0 <= alt <= tong

            yield khoa, int(alt), tong


def nhom_mac(mac):
    if mac == 0:
        return "0"
    if mac == 1:
        return "1"
    if mac <= 4:
        return "2-4"
    if mac <= 9:
        return "5-9"
    return ">=10"


cac_nhom = ["0", "1", "2-4", "5-9", ">=10"]
nguong_pct = [5, 10, 20]
nguong_mac_pop = [5, 10]

dem = {nhom: Counter() for nhom in cac_nhom}
kiem_tra_mac = Counter()
phan_bo_dai_dien = Counter()

cac_nguon = [doc_acount(file_toan_cuc, so_allele)]

for pop, file in zip(cac_pop, cac_file_pop):
    cac_nguon.append(
        doc_acount(file, 2 * len(theo_pop[pop]))
    )

cac_nguon.append(
    doc_acount(file_dai_dien, 2 * len(dai_dien))
)

# Đối chiếu allele count theo từng SNP
for cac_record in zip_longest(*cac_nguon):
    assert all(r is not None for r in cac_record)

    khoa, alt, tong = cac_record[0]
    record_pop = cac_record[1:-1]

    khoa_dd, alt_dd, tong_dd = cac_record[-1]

    assert all(r[0] == khoa for r in record_pop)
    assert khoa_dd == khoa

    assert sum(r[1] for r in record_pop) == alt
    assert sum(r[2] for r in record_pop) == tong

    assert alt_dd <= alt
    assert tong_dd - alt_dd <= tong - alt

    mac = min(alt, tong - alt)
    mac_dd = min(alt_dd, tong_dd - alt_dd)

    assert mac_dd <= mac

    kiem_tra_mac[mac] += 1
    phan_bo_dai_dien[mac_dd] += 1

    nhom = nhom_mac(mac)
    dem[nhom]["So_SNP"] += 1

    # Theo dõi minor allele toàn cục
    minor_la_alt = alt <= tong - alt

    tan_so_pop = [
        (a if minor_la_alt else n - a, n)
        for _, a, n in record_pop
    ]

    assert sum(a for a, n in tan_so_pop) == mac

    so_pop_mang = sum(a > 0 for a, n in tan_so_pop)
    mac_pop_max = max(a for a, n in tan_so_pop)

    if so_pop_mang == 1:
        dem[nhom]["Chi_mot_population"] += 1

    for nguong in nguong_pct:
        if any(100 * a >= nguong * n for a, n in tan_so_pop):
            dem[nhom][f"AF_ge_{nguong}pct"] += 1

    # Số bản sao minor allele lớn nhất trong Population
    for k in nguong_mac_pop:
        if mac_pop_max >= k:
            dem[nhom][f"MAC_pop_ge_{k}"] += 1

    # MAC trên tập đại diện gia đình
    if mac_dd == 0:
        dem[nhom]["MAC_dai_dien_0"] += 1

    for k in [2, 5, 10]:
        if mac_dd >= k:
            dem[nhom][f"MAC_dai_dien_ge_{k}"] += 1

    minor_dd = alt_dd if minor_la_alt else tong_dd - alt_dd

    if mac > 0 and minor_dd == 0:
        dem[nhom]["Minor_vang_mat_dai_dien"] += 1

assert kiem_tra_mac == phan_bo
assert sum(phan_bo_dai_dien.values()) == so_snp
assert sum(d["So_SNP"] for d in dem.values()) == so_snp

# Kiểm tra tính nhất quán của các ngưỡng
for nhom in cac_nhom:
    d = dem[nhom]

    assert d["AF_ge_20pct"] <= d["AF_ge_10pct"] <= d["AF_ge_5pct"]
    assert d["MAC_pop_ge_10"] <= d["MAC_pop_ge_5"]
    assert d["MAC_dai_dien_ge_10"] <= d["MAC_dai_dien_ge_5"]
    assert d["MAC_dai_dien_ge_5"] <= d["MAC_dai_dien_ge_2"]
    assert d["Minor_vang_mat_dai_dien"] <= d["MAC_dai_dien_0"]
    assert d["MAC_dai_dien_0"] + d["MAC_dai_dien_ge_2"] <= d["So_SNP"]

# Thống kê theo nhóm MAC toàn cục
file_bao_cao = thu_muc / "thong_ke_maf_population.csv"

tieu_de = [
    "Nhom_MAC",
    "So_SNP",
    "Chi_mot_population",
    "AF_ge_5pct",
    "AF_ge_10pct",
    "AF_ge_20pct",
    "MAC_pop_ge_5",
    "MAC_pop_ge_10",
    "MAC_dai_dien_0",
    "MAC_dai_dien_ge_2",
    "MAC_dai_dien_ge_5",
    "MAC_dai_dien_ge_10",
    "Minor_vang_mat_dai_dien"
]

cac_dong = [
    [nhom] + [dem[nhom][cot] for cot in tieu_de[1:]]
    for nhom in cac_nhom
]

ghi_csv(file_bao_cao, tieu_de, cac_dong)

# Phân bố mẫu theo Population
file_mau = thu_muc / "phan_bo_mau_population.csv"

ghi_csv(
    file_mau,
    [
        "Population",
        "So_ca_the",
        "So_nhom_gia_dinh",
        "So_ca_the_dai_dien"
    ],
    [
        [
            pop,
            len(theo_pop[pop]),
            len(nhom_gia_dinh[pop]),
            dem_dai_dien_pop[pop]
        ]
        for pop in cac_pop
    ]
)

# So sánh phân bố MAC giữa hai tập mẫu
file_so_sanh = thu_muc / "so_sanh_phan_bo_mac.csv"

ghi_csv(
    file_so_sanh,
    ["MAC", "So_SNP_toan_train_fold", "So_SNP_dai_dien"],
    [
        [mac, phan_bo[mac], phan_bo_dai_dien[mac]]
        for mac in sorted(set(phan_bo) | set(phan_bo_dai_dien))
    ]
)

ghi_json(thu_muc / "tong_hop_maf_population.json", {
    "Trang_thai": "DA_KIEM_CHUNG",
    "NST": nst,
    "Fold": fold,
    "So_population": len(cac_pop),
    "So_ca_the": cau_hinh["So_ca_the"],
    "So_allele": so_allele,
    "So_SNP": so_snp,
    "So_nhom_gia_dinh": len(theo_gia_dinh),
    "So_ca_the_dai_dien": len(dai_dien),
    "So_allele_dai_dien": 2 * len(dai_dien),
    "Quy_tac_chon_dai_dien": "SampleID nho nhat moi FamilyGroupFinal",
    "Nguong_AF_pct": nguong_pct,
    "Nguong_MAC_pop": nguong_mac_pop,
    "MAC_pop": "So ban sao minor allele toan cuc trong Population",
    "SHA256_script": hash_script,
    "SHA256_nguon": hash_nguon,
    "SHA256_checkpoint": bam_cac_file(cac_checkpoint),
    "SHA256_dau_ra": bam_cac_file([
        file_bao_cao, file_mau, file_so_sanh
    ])
})

print("\nSố Population:", len(cac_pop))
print("Số SNP:", so_snp)
print("Số cá thể Training:", cau_hinh["So_ca_the"])
print("Số nhóm gia đình:", len(theo_gia_dinh))
print("Số cá thể đại diện:", len(dai_dien))

print("\nPopulation\tCa the\tNhom gia dinh\tDai dien")

for pop in cac_pop:
    print(
        pop,
        len(theo_pop[pop]),
        len(nhom_gia_dinh[pop]),
        dem_dai_dien_pop[pop],
        sep="\t"
    )

print("\n" + "\t".join(tieu_de))

for dong in cac_dong:
    print(*dong, sep="\t")

print("\nMAC toi thieu\tToan Training Fold\tDai dien gia dinh")

for k in [1, 2, 5, 10, 20, 50]:
    print(
        k,
        sum(n for m, n in phan_bo.items() if m >= k),
        sum(n for m, n in phan_bo_dai_dien.items() if m >= k),
        sep="\t"
    )
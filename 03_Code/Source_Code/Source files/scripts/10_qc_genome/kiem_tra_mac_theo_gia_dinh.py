from pathlib import Path
from collections import Counter
import subprocess
import csv
import numpy as np

from kiem_tra_maf_mac import (
    genome, splits, dau_ra, plink,
    chuan_bi, xu_ly_nst,
    ghi_csv, ghi_json, bam_cac_file
)

nst = 22
fold = 1

cau_hinh = chuan_bi(fold)
phan_bo, checkpoint = xu_ly_nst(nst, cau_hinh)

thu_muc = dau_ra / "theo_gia_dinh" / f"chr{nst}_fold{fold}"
thu_muc.mkdir(parents=True, exist_ok=True)

prefix = genome / f"chr{nst}_train_gon"
file_acount = dau_ra / f"chr{nst}_fold{fold}.acount"

so_allele = cau_hinh["So_allele"]

# Đọc nhóm gia đình của Training Fold
gia_dinh = {}

with (splits / "cv_folds.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    for r in csv.DictReader(f):
        if int(r["CV_Fold"]) != fold:
            mau = r["SampleID"]

            assert mau not in gia_dinh
            gia_dinh[mau] = r["FamilyGroupFinal"]

assert len(gia_dinh) == cau_hinh["So_ca_the"]
assert all(gia_dinh.values())

# Chọn SNP có MAC từ 2 đến 9
ung_vien = {}

with file_acount.open(encoding="utf-8") as f:
    cot = f.readline().lstrip("#").split()

    for dong in f:
        r = dict(zip(cot, dong.split()))

        alt = int(float(r["ALT1_CT"]))
        tong = int(r["OBS_CT"])
        ref = tong - alt

        assert tong == so_allele

        mac = min(ref, alt)

        if 2 <= mac <= 9:
            minor = r["ALT"] if alt <= ref else r["REF"]

            vid = r["ID"]
            assert vid not in ung_vien

            ung_vien[vid] = (
                mac, minor, r["REF"], r["ALT"]
            )

assert len(ung_vien) == sum(
    phan_bo[k] for k in range(2, 10)
)

file_extract = thu_muc / "snp_mac_2_9.txt"

with file_extract.open("w", encoding="utf-8") as f:
    for vid in ung_vien:
        f.write(vid + "\n")

out = thu_muc / "genotype_mac_2_9"

subprocess.run([
    str(plink),
    "--pfile", str(prefix),
    "--keep", str(cau_hinh["File_keep"]),
    "--extract", str(file_extract),
    "--export", "Av",
    "--threads", "4",
    "--memory", "2048",
    "--out", str(out)
], check=True)

# Mã hóa nhóm gia đình thành số nguyên
ma_gia_dinh = {
    nhom: i
    for i, nhom in enumerate(sorted(set(gia_dinh.values())))
}

dem = {k: Counter() for k in range(2, 10)}
da_gap = set()

file_traw = out.with_suffix(".traw")

with file_traw.open(encoding="utf-8") as f:
    cot = f.readline().split()

    assert cot[:6] == [
        "CHR", "SNP", "(C)M", "POS", "COUNTED", "ALT"
    ] or cot[:6] == [
        "CHR", "SNP", "CM", "POS", "COUNTED", "ALT"
    ]

    # Khớp chính xác FID_IID với SampleID
    map_mau = {
        f"{mau}_{mau}": mau for mau in gia_dinh
    }

    danh_sach_mau = [map_mau[c] for c in cot[6:]]

    assert len(danh_sach_mau) == len(gia_dinh)
    assert set(danh_sach_mau) == set(gia_dinh)

    nhom_mau = np.array([
        ma_gia_dinh[gia_dinh[mau]]
        for mau in danh_sach_mau
    ])

    for dong in f:
        chrom, vid, cm, pos, counted, other, gt = (
            dong.split(maxsplit=6)
        )

        assert vid in ung_vien
        assert vid not in da_gap

        mac, minor, ref, alt = ung_vien[vid]

        assert vid == f"{chrom}:{pos}:{ref}:{alt}"
        assert {counted, other} == {ref, alt}

        genotype = np.fromstring(
            gt, dtype=np.int16, sep=" "
        )

        assert len(genotype) == len(danh_sach_mau)
        assert np.all((genotype >= 0) & (genotype <= 2))

        # Chuyển sang số bản sao minor allele
        if counted != minor:
            genotype = 2 - genotype

        assert genotype.sum() == mac

        nhom_mang = np.unique(
            nhom_mau[genotype > 0]
        )

        so_nhom = len(nhom_mang)

        assert 1 <= so_nhom <= mac

        dem[mac]["So_SNP"] += 1

        if so_nhom == 1:
            dem[mac]["Mot_nhom"] += 1
        elif so_nhom == 2:
            dem[mac]["Hai_nhom"] += 1
        else:
            dem[mac]["Tu_ba_nhom"] += 1

        da_gap.add(vid)

assert da_gap == set(ung_vien)

tieu_de = [
    "MAC",
    "So_SNP",
    "Mot_nhom",
    "Hai_nhom",
    "Tu_ba_nhom",
    "Ty_le_mot_nhom_pct"
]

bao_cao = []

for mac in range(2, 10):
    d = dem[mac]

    assert d["So_SNP"] == phan_bo[mac]
    assert d["So_SNP"] == (
        d["Mot_nhom"] +
        d["Hai_nhom"] +
        d["Tu_ba_nhom"]
    )

    bao_cao.append([
        mac,
        d["So_SNP"],
        d["Mot_nhom"],
        d["Hai_nhom"],
        d["Tu_ba_nhom"],
        round(100 * d["Mot_nhom"] / d["So_SNP"], 4)
        if d["So_SNP"] else 0
    ])

file_bao_cao = thu_muc / "thong_ke_mac_gia_dinh.csv"

ghi_csv(file_bao_cao, tieu_de, bao_cao)

ghi_json(thu_muc / "tong_hop_mac_gia_dinh.json", {
    "NST": nst,
    "Fold": fold,
    "So_ca_the": len(gia_dinh),
    "So_nhom_gia_dinh": len(ma_gia_dinh),
    "So_SNP": len(ung_vien),
    "SHA256_nguon": {
        **checkpoint["SHA256_dau_vao"],
        **checkpoint["SHA256_dau_ra"]
    },
    "SHA256_script": bam_cac_file([
        Path(__file__).resolve()
    ]),
    "SHA256_dau_ra": bam_cac_file([
        file_extract,
        file_traw,
        file_bao_cao
    ])
})

print("Số SNP kiểm tra:", len(ung_vien))
print("Số nhóm gia đình:", len(ma_gia_dinh))

print("\n" + "\t".join(tieu_de))

for dong in bao_cao:
    print(*dong, sep="\t")

print("\nNhóm MAC\tTổng SNP\tChỉ một gia đình\tTỷ lệ (%)")

for bat_dau, ket_thuc in [(2, 4), (5, 9)]:
    tong = sum(
        dem[k]["So_SNP"]
        for k in range(bat_dau, ket_thuc + 1)
    )

    mot_nhom = sum(
        dem[k]["Mot_nhom"]
        for k in range(bat_dau, ket_thuc + 1)
    )

    print(
        f"{bat_dau}-{ket_thuc}",
        tong,
        mot_nhom,
        round(100 * mot_nhom / tong, 4),
        sep="\t"
    )
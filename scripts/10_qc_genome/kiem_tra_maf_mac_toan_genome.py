from pathlib import Path
from collections import Counter
import sys

from kiem_tra_maf_mac import (
    goc,
    dau_ra,
    chuan_bi,
    xu_ly_nst,
    tinh_sha256,
    bam_cac_file,
    ghi_csv,
    ghi_json,
    in_thong_ke,
    nguong_mac
)

fold = int(sys.argv[1]) if len(sys.argv) > 1 else 1

cau_hinh = chuan_bi(fold)
so_allele = cau_hinh["So_allele"]

phan_bo = Counter()
bao_cao = []
hash_phan_bo = {}
hash_checkpoint = {}

for nst in range(1, 23):
    dem, checkpoint = xu_ly_nst(nst, cau_hinh)

    so_snp = sum(dem.values())

    assert so_snp == checkpoint["So_SNP"]

    phan_bo.update(dem)

    dong = [
        nst,
        so_snp,
        dem[0],
        dem[1],
        dem[2]
    ]

    for nguong in nguong_mac:
        dong.append(
            sum(n for mac, n in dem.items() if mac >= nguong)
        )

    bao_cao.append(dong)

    file_phan_bo = dau_ra / f"chr{nst}_fold{fold}_phan_bo.csv"
    file_checkpoint = dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"

    hash_phan_bo.update(bam_cac_file([file_phan_bo]))
    hash_checkpoint.update(bam_cac_file([file_checkpoint]))

tong_snp = sum(phan_bo.values())

assert len(bao_cao) == 22
assert len(hash_phan_bo) == 22
assert len(hash_checkpoint) == 22
assert tong_snp == cau_hinh["QC"]["So_SNP_giu"]

file_theo_nst = dau_ra / f"fold{fold}_maf_mac_theo_nst.csv"
file_toan_genome = dau_ra / f"fold{fold}_phan_bo_maf_mac_genome.csv"

tieu_de = [
    "NST",
    "Tong_SNP",
    "Monomorphic",
    "Singleton",
    "Doubleton"
]

tieu_de.extend(
    f"MAC_ge_{nguong}" for nguong in nguong_mac
)

ghi_csv(file_theo_nst, tieu_de, bao_cao)

ghi_csv(
    file_toan_genome,
    ["MAC", "MAF", "So_SNP"],
    (
        [mac, mac / so_allele, n]
        for mac, n in sorted(phan_bo.items())
    )
)

tong_hop = {
    "Trang_thai": "DA_KIEM_CHUNG",
    "Fold": fold,
    "So_NST": len(bao_cao),
    "So_ca_the": cau_hinh["So_ca_the"],
    "So_allele": so_allele,
    "Tong_SNP": tong_snp,
    "Monomorphic": phan_bo[0],
    "Singleton": phan_bo[1],
    "Doubleton": phan_bo[2],
    "Polymorphic": tong_snp - phan_bo[0],
    "So_SNP_theo_MAC": {
        str(nguong): sum(
            n for mac, n in phan_bo.items()
            if mac >= nguong
        )
        for nguong in nguong_mac
    },
    "SHA256_dau_vao_chung": cau_hinh["SHA256_chung"],
    "SHA256_phan_bo_NST": hash_phan_bo,
    "SHA256_checkpoint_NST": hash_checkpoint,
    "SHA256_dau_ra": bam_cac_file([
        file_theo_nst,
        file_toan_genome
    ]),
    "SHA256_script_tong_hop": tinh_sha256(
        Path(__file__).resolve()
    )
}

ghi_json(
    dau_ra / f"tong_hop_maf_mac_fold{fold}.json",
    tong_hop
)

print("Số NST:", len(bao_cao))
in_thong_ke(phan_bo, so_allele)
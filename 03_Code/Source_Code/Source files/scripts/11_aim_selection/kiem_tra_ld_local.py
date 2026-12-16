"""
Kiểm chứng Greedy LD pruning trên Local AIM.

Local MAC:

    AC = sum(X_i)

    MAC = min(AC, 2 * N - AC)

Trong đó:
    X_i: Genotype của cá thể i, nhận giá trị 0, 1, 2.
    AC: Số allele được đếm trong Superpopulation.
    N: Số cá thể thuộc Superpopulation của Training.

    MAC = 0: Monomorphic.
    1 <= MAC <= 4: Allele hiếm trong nhóm.
    MAC >= 5: Đạt ngưỡng MAC đang dùng ở QC toàn Training.

Chuẩn hóa genotype:

    Z = (X - Mean(X)) / sqrt(sum((X - Mean(X))**2))

Unphased r2:

    r2_ij = (sum(Z_i * Z_j))**2

Điều kiện loại SNP:

    abs(POS_i - POS_j) <= cua_so_kb * 1000

    r2_ij >= nguong_r2

Tỷ lệ giảm số cặp cần tính:

    Giam = (1 - N_truc_tiep / N_day_du) * 100

Trong đó:
    N_truc_tiep: Số cặp được tính bởi Greedy trực tiếp.
    N_day_du: Tổng số cặp trong cửa sổ.

Khảo sát:
    5 Superpopulation.
    3 cấu hình LD.
    3 phương pháp ưu tiên.
    Tổng cộng 45 cấu hình.

Sử dụng Local AIM Top 1% toàn genome trên chr22 Fold 1.
Kiểm chứng chính xác từng VariantID giữa hai thuật toán.
Chưa lọc lại Local MAC.
Không sử dụng Validation và Test.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, genome, plink, splits, dau_ra,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

from greedy_ld_truc_tiep import (
    chuan_hoa_genotype,
    greedy_truc_tiep,
    greedy_do_thi
)

nst = 22
fold = 1

cac_sieu_pop = ["AFR", "AMR", "EAS", "EUR", "SAS"]

phuong_phap = ["GST", "In", "MI"]

cac_cau_hinh = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

aim = goc / "data/processed/aim_selection"

thu_muc_ung_vien = (
    aim / f"ung_vien_genome/fold{fold}"
)

thu_muc = aim / f"ld_local/chr{nst}_fold{fold}"

thu_muc.mkdir(
    parents=True,
    exist_ok=True
)

file_checkpoint = thu_muc / "checkpoint.json"

if file_checkpoint.exists():
    raise SystemExit(
        "Checkpoint đã tồn tại. Không ghi đè kết quả."
    )

hash_nguon = {}
cac_file_dau_ra = []
cac_lenh = {}


def kiem_tra_file(file, ds):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    assert hash_nguon[ten] == ds[ten], ten


def luu_csv(df, file):
    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(file_tam, index=False)
    file_tam.replace(file)

    cac_file_dau_ra.append(file)


# Kiểm tra checkpoint xếp hạng toàn genome
file_cp_ung_vien = (
    thu_muc_ung_vien / "checkpoint.json"
)

cp_ung_vien = doc_json(file_cp_ung_vien)

assert cp_ung_vien["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp_ung_vien["Fold"] == fold
assert cp_ung_vien["Xep_hang_toan_genome"] is True
assert cp_ung_vien["Chi_giu_diem_duong"] is True
assert cp_ung_vien["Da_LD_pruning"] is False

for ten in cp_ung_vien["SHA256_script"]:
    kiem_tra_file(
        goc / ten,
        cp_ung_vien["SHA256_script"]
    )


# Kiểm tra bộ Greedy đã được kiểm chứng
file_cp_greedy = (
    aim
    / "ld/chr22_fold1_v2"
    / "greedy_truc_tiep/checkpoint.json"
)

cp_greedy = doc_json(file_cp_greedy)

assert cp_greedy["So_cau_hinh"] == 27

assert (
    cp_greedy["So_cau_hinh_khop_hoan_toan"] == 27
)

assert cp_greedy["Kiem_tra_tung_VariantID"] is True

file_greedy = Path(__file__).resolve().with_name(
    "greedy_ld_truc_tiep.py"
)

kiem_tra_file(
    file_greedy,
    cp_greedy["SHA256_script"]
)

for ten in cp_greedy["SHA256_dau_ra"]:
    kiem_tra_file(
        goc / ten,
        cp_greedy["SHA256_dau_ra"]
    )


# Kiểm tra QC và CV
file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_cv = splits / "cv_folds.csv"

for file in [file_khoa, file_cv]:
    kiem_tra_file(
        file,
        cp_ung_vien["SHA256_nguon"]
    )

khoa = doc_json(file_khoa)
qc = khoa["QC_genome"]

assert qc["Trang_thai"] == "DA_CO_DINH"
assert qc["MAC_toi_thieu"] == 5

file_cp_fold = (
    dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
)

kiem_tra_file(
    file_cp_fold,
    qc["SHA256_bao_cao"]
)

cp_fold = doc_json(file_cp_fold)

file_cp_mac = (
    dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
)

kiem_tra_file(
    file_cp_mac,
    cp_fold["SHA256_checkpoint_NST"]
)

cp_mac = doc_json(file_cp_mac)

assert cp_mac["NST"] == nst
assert cp_mac["Fold"] == fold

pfile = genome / f"chr{nst}_train_gon"

for file in [
    plink,
    pfile.with_suffix(".pgen"),
    pfile.with_suffix(".pvar"),
    pfile.with_suffix(".psam")
]:
    kiem_tra_file(
        file,
        cp_mac["SHA256_dau_vao"]
    )


# Kiểm tra điểm AIM ban đầu
thu_muc_diem = aim / "diem_aim"

file_cp_diem = (
    thu_muc_diem
    / f"chr{nst}_fold{fold}_checkpoint.json"
)

kiem_tra_file(
    file_cp_diem,
    cp_ung_vien["SHA256_nguon"]
)

cp_diem = doc_json(file_cp_diem)

assert cp_diem["NST"] == nst
assert cp_diem["Fold"] == fold

file_diem = (
    thu_muc_diem
    / f"chr{nst}_fold{fold}_diem_aim.npy"
)

file_snp = goc / cp_diem["Thu_tu_SNP"]

for file in [file_diem, file_snp]:
    kiem_tra_file(
        file,
        cp_ung_vien["SHA256_nguon"]
    )

mang_diem = np.load(
    file_diem,
    mmap_mode="r",
    allow_pickle=False
)

ds_snp_qc = pd.read_csv(
    file_snp,
    header=None,
    names=["VariantID"],
    dtype=str
)["VariantID"].to_numpy()

assert len(ds_snp_qc) == cp_diem["So_SNP"]

assert mang_diem.shape == (
    len(ds_snp_qc), 21
)

assert mang_diem.dtype == np.float64


# Đọc mẫu Training
cv = pd.read_csv(file_cv)

assert cv["SampleID"].is_unique

mau = cv.loc[
    cv["CV_Fold"] != fold
].copy()

assert len(mau) == cp_mac["So_ca_the"]
assert len(mau) == cp_diem["So_ca_the"]

assert sorted(
    mau["Superpopulation"].unique()
) == cac_sieu_pop


# Đọc tập ứng viên Local
cac_ung_vien = {}

tap_id = set()

for sp in cac_sieu_pop:

    file = (
        thu_muc_ung_vien / sp / f"chr{nst}.csv"
    )

    kiem_tra_file(
        file,
        cp_ung_vien["SHA256_dau_ra"]
    )

    df = pd.read_csv(
        file,
        float_precision="round_trip"
    )

    assert len(df) > 0
    assert df["VariantID"].is_unique
    assert (df["NST"] == nst).all()

    dong_qc = df["Dong_QC"].to_numpy(
        dtype=np.int64
    )

    assert (dong_qc >= 0).all()

    assert (
        dong_qc < len(ds_snp_qc)
    ).all()

    assert np.array_equal(
        df["VariantID"].to_numpy(),
        ds_snp_qc[dong_qc]
    )

    # Đối chiếu điểm với mảng AIM ban đầu
    for pp in phuong_phap:

        ten = f"{pp}_{sp}"

        i = cp_diem["Cot_diem"].index(ten)

        assert np.array_equal(
            df[ten].to_numpy(),
            mang_diem[dong_qc, i]
        )

    muc_top = df[[
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]].to_numpy()

    assert np.isin(
        muc_top, [0, 1, 5, 10]
    ).all()

    assert (muc_top > 0).any(axis=1).all()

    cac_ung_vien[sp] = df

    tap_id.update(df["VariantID"])

del mang_diem
del ds_snp_qc


# Đọc POS và REF từ PVAR
thong_tin = {}

with pfile.with_suffix(".pvar").open(
    encoding="utf-8"
) as f:

    for dong in f:

        if dong.startswith("#"):
            continue

        chrom, pos, vid, ref, alt = dong.split()[:5]

        if vid not in tap_id:
            continue

        assert int(chrom) == nst
        assert vid not in thong_tin

        assert ref in {"A", "C", "G", "T"}
        assert alt in {"A", "C", "G", "T"}
        assert ref != alt

        thong_tin[vid] = (
            int(pos), ref
        )

assert set(thong_tin) == tap_id


def xuat_genotype(sp, ids, tap_mau):
    thu_muc_sp = thu_muc / sp

    thu_muc_sp.mkdir(
        parents=True,
        exist_ok=True
    )

    file_keep = thu_muc_sp / "train.keep"
    file_extract = thu_muc_sp / "ung_vien.txt"

    with file_keep.open(
        "w", encoding="utf-8", newline="\n"
    ) as f:

        f.write("#FID\tIID\n")

        for iid in sorted(tap_mau):
            f.write(f"{iid}\t{iid}\n")

    file_extract.write_text(
        "\n".join(ids) + "\n",
        encoding="utf-8"
    )

    cac_file_dau_ra.extend([
        file_keep, file_extract
    ])

    with TemporaryDirectory(
        prefix="tam_genotype_",
        dir=thu_muc_sp
    ) as tam:

        prefix = Path(tam) / "genotype_local"

        lenh = [
            str(plink),
            "--pfile", str(pfile),
            "--keep", str(file_keep),
            "--extract", str(file_extract),
            "--export", "A",
            "--threads", "4",
            "--memory", "2048",
            "--out", str(prefix)
        ]

        cac_lenh[sp] = lenh

        subprocess.run(
            lenh,
            check=True,
            stdout=subprocess.DEVNULL
        )

        raw = pd.read_csv(
            prefix.with_suffix(".raw"),
            sep=r"\s+"
        )

        raw = raw.rename(
            columns={"#FID": "FID"}
        )

        assert raw["IID"].is_unique
        assert len(raw) == len(tap_mau)

        assert set(raw["IID"]) == tap_mau

        assert (
            raw["FID"].astype(str)
            == raw["IID"].astype(str)
        ).all()

        cot_genotype = [
            f"{vid}_{thong_tin[vid][1]}"
            for vid in ids
        ]

        assert set(raw.columns[6:]) == (
            set(cot_genotype)
        )

        genotype = raw[cot_genotype].to_numpy(
            dtype=np.float64
        ).T.copy()

        assert genotype.shape == (
            len(ids), len(tap_mau)
        )

        assert np.isin(
            genotype, [0, 1, 2]
        ).all()

        file_log = thu_muc_sp / "genotype.log"

        shutil.copy2(
            prefix.with_suffix(".log"),
            file_log
        )

        cac_file_dau_ra.append(file_log)

    return genotype


def tinh_ld_day_du(x, vi_tri):
    so_snp = len(vi_tri)

    phai = np.searchsorted(
        vi_tri,
        vi_tri + 500000,
        side="right"
    )

    cap_a = np.repeat(
        np.arange(so_snp),
        phai - np.arange(so_snp) - 1
    )

    cap_b = np.concatenate([
        np.arange(i + 1, phai[i])
        for i in range(so_snp)
    ])

    assert len(cap_a) == len(cap_b)

    khoang_cach = (
        vi_tri[cap_b] - vi_tri[cap_a]
    )

    assert (cap_a < cap_b).all()

    assert (khoang_cach <= 500000).all()

    r2 = np.empty(
        len(cap_a),
        dtype=np.float64
    )

    for a in range(0, len(cap_a), 1024):

        b = min(a + 1024, len(cap_a))

        r = np.einsum(
            "ij,ij->i",
            x[cap_a[a:b]],
            x[cap_b[a:b]]
        )

        r2[a:b] = np.clip(
            r ** 2, 0, 1
        )

    assert np.isfinite(r2).all()

    return cap_a, cap_b, khoang_cach, r2


ket_qua_mac = []
ket_qua_ld = []

for sp in cac_sieu_pop:

    ung_vien = cac_ung_vien[sp].copy()

    ung_vien["POS"] = [
        thong_tin[vid][0]
        for vid in ung_vien["VariantID"]
    ]

    ung_vien = ung_vien.sort_values(
        ["POS", "VariantID"]
    ).reset_index(drop=True)

    ids = ung_vien["VariantID"].to_numpy()
    vi_tri = ung_vien["POS"].to_numpy()

    so_snp = len(ids)

    assert (np.diff(vi_tri) > 0).all()

    tap_mau = set(
        mau.loc[
            mau["Superpopulation"] == sp,
            "SampleID"
        ]
    )

    so_mau = len(tap_mau)

    genotype = xuat_genotype(
        sp, ids, tap_mau
    )

    # Tính Local MAC
    ac = genotype.sum(
        axis=1,
        dtype=np.int64
    )

    mac = np.minimum(
        ac, 2 * so_mau - ac
    )

    assert (mac >= 0).all()

    assert (mac <= so_mau).all()

    mac_0 = mac == 0

    mac_1_4 = (
        (mac >= 1)
        & (mac <= 4)
    )

    mac_5 = mac >= 5

    assert (
        mac_0.sum()
        + mac_1_4.sum()
        + mac_5.sum()
        == so_snp
    )

    x, da_hinh = chuan_hoa_genotype(
        genotype
    )

    del genotype

    assert np.array_equal(
        da_hinh,
        ~mac_0
    )

    # Local AIM điểm dương phải đa hình trong nhóm
    assert not mac_0.any(), (
        sp,
        "Có Local AIM monomorphic",
        int(mac_0.sum())
    )

    ket_qua_mac.append({
        "Superpopulation": sp,
        "So_ca_the": so_mau,
        "So_SNP": so_snp,
        "MAC_0": int(mac_0.sum()),
        "MAC_1_4": int(mac_1_4.sum()),
        "MAC_ge_5": int(mac_5.sum()),
        "MAC_1_4_pct": float(
            100 * mac_1_4.mean()
        )
    })

    # Tính toàn bộ cặp LD một lần để đối chứng
    cap_a, cap_b, khoang_cach, r2 = (
        tinh_ld_day_du(x, vi_tri)
    )

    danh_sach_giu = ung_vien.copy()
    danh_sach_giu["MAC_local"] = mac

    for cua_so, nguong in cac_cau_hinh:

        trong_cua_so = (
            khoang_cach <= cua_so * 1000
        )

        so_cap_day_du = int(
            trong_cua_so.sum()
        )

        mask = (
            trong_cua_so
            & (r2 >= nguong)
        )

        a = cap_a[mask]
        b = cap_b[mask]

        do_thi = csr_matrix(
            (
                np.ones(
                    2 * len(a),
                    dtype=np.uint8
                ),
                (
                    np.concatenate([a, b]),
                    np.concatenate([b, a])
                )
            ),
            shape=(so_snp, so_snp)
        )

        assert do_thi.nnz == 2 * len(a)

        for pp in phuong_phap:

            diem = ung_vien[
                f"{pp}_{sp}"
            ].to_numpy()

            thu_tu = np.lexsort(
                (ids, -diem)
            )

            giu_cu = greedy_do_thi(
                do_thi,
                thu_tu
            )

            giu_moi, so_cap_tinh = greedy_truc_tiep(
                x,
                vi_tri,
                thu_tu,
                cua_so,
                nguong
            )

            sai_khac = int(
                (giu_cu != giu_moi).sum()
            )

            assert sai_khac == 0, (
                sp, pp, cua_so,
                nguong, sai_khac
            )

            assert not (
                giu_moi[a] & giu_moi[b]
            ).any()

            assert (
                so_cap_tinh <= so_cap_day_du
            )

            so_giu = int(giu_moi.sum())

            assert so_giu > 0

            ket_qua_ld.append({
                "Superpopulation": sp,
                "Cua_so_kb": cua_so,
                "Nguong_r2": nguong,
                "Phuong_phap": pp,
                "So_SNP_ban_dau": so_snp,
                "So_SNP_giu": so_giu,
                "So_SNP_sai_khac": sai_khac,
                "Giu_MAC_1_4": int(
                    (giu_moi & mac_1_4).sum()
                ),
                "So_cap_day_du": so_cap_day_du,
                "So_cap_tinh_truc_tiep": so_cap_tinh,
                "Giam_so_cap_pct": (
                    100 * (
                        1 - so_cap_tinh / so_cap_day_du
                    )
                    if so_cap_day_du else 0.0
                )
            })

            ten = f"Giu_{pp}_{cua_so}kb_r2_{nguong}"

            danh_sach_giu[ten] = giu_moi

    luu_csv(
        danh_sach_giu,
        thu_muc / sp / "danh_sach_snp_giu.csv"
    )

    del x, cap_a, cap_b, khoang_cach, r2

    print(
        f"{sp}: {so_snp} SNP, 9/9 cấu hình khớp",
        flush=True
    )


df_mac = pd.DataFrame(ket_qua_mac)
df_ld = pd.DataFrame(ket_qua_ld)

assert len(df_mac) == 5
assert len(df_ld) == 45

assert (
    df_ld["So_SNP_sai_khac"] == 0
).all()

luu_csv(
    df_mac,
    thu_muc / "khao_sat_mac_local.csv"
)

luu_csv(
    df_ld,
    thu_muc / "so_sanh_greedy_local.csv"
)

hash_nguon.update(
    bam_cac_file([
        file_cp_ung_vien,
        file_cp_greedy
    ])
)

ghi_json(
    file_checkpoint,
    {
        "Trang_thai": "DA_KIEM_CHUNG",
        "NST": nst,
        "Fold": fold,
        "Superpopulation": cac_sieu_pop,
        "Top_pct": 1.0,
        "Xep_hang_toan_genome": True,
        "So_cau_hinh": len(df_ld),
        "So_cau_hinh_khop_hoan_toan": int(
            (df_ld["So_SNP_sai_khac"] == 0).sum()
        ),
        "So_SNP_monomorphic": int(
            df_mac["MAC_0"].sum()
        ),
        "Loc_lai_MAC_local": False,
        "Kiem_tra_tung_VariantID": True,
        "Ap_dung_bo_loc_chinh_thuc": False,
        "Lenh_PLINK": cac_lenh,
        "SHA256_nguon": hash_nguon,
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve(),
            file_greedy
        ]),
        "SHA256_dau_ra": bam_cac_file(
            cac_file_dau_ra
        )
    }
)

print("\nMAC local")

print(
    df_mac.round(4).to_string(index=False)
)

print("\nSố SNP sau pruning")

print(
    df_ld.pivot(
        index=[
            "Superpopulation",
            "Cua_so_kb",
            "Nguong_r2"
        ],
        columns="Phuong_phap",
        values="So_SNP_giu"
    ).to_string()
)

print(
    "\nSố cấu hình khớp:",
    int((df_ld["So_SNP_sai_khac"] == 0).sum()),
    "/", len(df_ld)
)
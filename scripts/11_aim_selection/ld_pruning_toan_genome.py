"""
LD pruning toàn genome ưu tiên điểm ancestry.

1. Tập ứng viên:

    Union_t = Top_GST_t hop Top_In_t hop Top_MI_t

    t: Mức Top 0.1%, 0.5% hoặc 1%.

2. Local MAC:

    AC = sum(X_i)

    MAC = min(AC, 2 * N - AC)

3. Chuẩn hóa genotype:

    Z = (X - Mean(X)) / sqrt(sum((X - Mean(X))**2))

4. Unphased r2:

    r2_ij = (sum(Z_i * Z_j))**2

5. Điều kiện loại SNP j:

    abs(POS_i - POS_j) <= cua_so_kb * 1000

    r2_ij >= nguong_r2

6. Khôi phục Top riêng:

    Keep_top = Keep_union giao Top_method

7. Tỷ lệ giảm SNP:

    Reduction = (1 - N_keep / N_initial) * 100

Trong đó:
    X: Vector genotype 0, 1, 2.
    N: Số cá thể dùng để tính LD.
    Z: Vector genotype chuẩn hóa.
    POS: Vị trí vật lý của SNP.
    N_keep: Số SNP được giữ.
    N_initial: Số SNP ban đầu.

Global và Flat sử dụng Training gộp.
Local sử dụng Training thuộc Superpopulation tương ứng.

Mỗi mức Union phải thực hiện Greedy riêng.
Không suy ra Union Top nhỏ bằng cách cắt
kết quả Greedy của Union Top lớn.

Sử dụng lại thuật toán Greedy đã kiểm chứng.
Lưu Boolean Mask thay vì nhiều danh sách SNP.
Resume theo NST, Fold và cấp phân loại.
Không áp dụng thêm bộ lọc Local MAC.
Không sử dụng Validation và Test.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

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
    greedy_truc_tiep
)

aim = goc / "data/processed/aim_selection"

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

phuong_phap = ["GST", "In", "MI"]

cac_muc = [1, 5, 10]

cac_cau_hinh = [
    (100, 0.8),
    (500, 0.5),
    (500, 0.2)
]

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_cv = splits / "cv_folds.csv"

file_greedy = Path(__file__).resolve().with_name(
    "greedy_ld_truc_tiep.py"
)

thu_muc_greedy = (
    aim / "ld/chr22_fold1_v2/greedy_truc_tiep"
)

thu_muc_local = aim / "ld_local/chr22_fold1"

hash_da_kiem_tra = {}


def ten_file(file):
    return file.relative_to(goc).as_posix()


def lay_hash(file):
    ten = ten_file(file)

    if ten not in hash_da_kiem_tra:
        hash_da_kiem_tra[ten] = tinh_sha256(file)

    return hash_da_kiem_tra[ten]


def kiem_tra_hash(ds, nguon):
    for ten, ma_bam in ds.items():
        thuc_te = lay_hash(goc / ten)

        assert thuc_te == ma_bam, ten

        nguon[ten] = thuc_te


def kiem_tra_file(file, ds, nguon):
    ten = ten_file(file)

    assert ten in ds, ten

    kiem_tra_hash(
        {ten: ds[ten]},
        nguon
    )


def luu_csv(df, file):
    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(file_tam, index=False)
    file_tam.replace(file)


def tao_keep(file, ids):
    noi_dung = "#FID\tIID\n" + "".join(
        f"{iid}\t{iid}\n"
        for iid in sorted(ids)
    )

    if file.exists():
        assert file.read_text(
            encoding="utf-8"
        ) == noi_dung

    else:
        file.write_text(
            noi_dung,
            encoding="utf-8",
            newline="\n"
        )


def doc_pvar(pfile, tap_id, nst):
    thong_tin = {}

    if not tap_id:
        return thong_tin

    with pfile.with_suffix(".pvar").open(
        encoding="utf-8"
    ) as f:

        for dong in f:
            if dong.startswith("#"):
                continue

            chrom, pos, vid, ref, alt = (
                dong.split()[:5]
            )

            if vid not in tap_id:
                continue

            assert int(chrom) == nst
            assert vid not in thong_tin

            assert ref in {"A", "C", "G", "T"}
            assert alt in {"A", "C", "G", "T"}
            assert ref != alt

            thong_tin[vid] = (int(pos), ref)

    assert set(thong_tin) == tap_id

    return thong_tin


def xuat_genotype(
    pfile, ids, tap_mau,
    thong_tin, thu_muc
):
    file_keep = thu_muc / "train.keep"
    file_extract = thu_muc / "ung_vien.txt"

    tao_keep(file_keep, tap_mau)

    file_extract.write_text(
        "".join(f"{vid}\n" for vid in ids),
        encoding="utf-8"
    )

    cac_file = [file_keep, file_extract]

    if len(ids) == 0:
        return (
            np.empty(
                (0, len(tap_mau)),
                dtype=np.float64
            ),
            [],
            cac_file
        )

    with TemporaryDirectory(
        prefix="tam_genotype_",
        dir=thu_muc
    ) as tam:

        prefix = Path(tam) / "genotype"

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

        assert len(raw.columns[6:]) == len(ids)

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

        file_log = thu_muc / "genotype.log"

        shutil.copy2(
            prefix.with_suffix(".log"),
            file_log
        )

        cac_file.append(file_log)

        del raw

    return genotype, lenh, cac_file


def kiem_tra_pilot_local(
    df, cap, cp_local, nguon
):
    file = (
        thu_muc_local
        / cap
        / "danh_sach_snp_giu.csv"
    )

    kiem_tra_file(
        file,
        cp_local["SHA256_dau_ra"],
        nguon
    )

    pilot = pd.read_csv(file)

    assert np.array_equal(
        df["VariantID"].to_numpy(),
        pilot["VariantID"].to_numpy()
    )

    assert np.array_equal(
        df["MAC"].to_numpy(),
        pilot["MAC_local"].to_numpy()
    )

    so_khop = 0

    for cua_so, nguong in cac_cau_hinh:
        for pp in phuong_phap:

            ten_cu = (
                f"Giu_{pp}_{cua_so}kb_r2_{nguong}"
            )

            ten_moi = (
                f"Giu_top10_{pp}_{cua_so}kb_r2_{nguong}"
            )

            assert np.array_equal(
                df[ten_moi].to_numpy(),
                pilot[ten_cu].to_numpy()
            ), (cap, pp, cua_so, nguong)

            so_khop += 1

    return so_khop


def xu_ly(
    nst, fold, cap,
    df, pfile, tap_mau,
    thong_tin, nguon,
    cp_local
):
    thu_muc = (
        aim
        / f"ld_genome/fold{fold}"
        / cap
        / f"chr{nst}"
    )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_cp = thu_muc / "checkpoint.json"

    file_snp_giu = (
        thu_muc / "danh_sach_snp_giu.csv"
    )

    file_ket_qua = thu_muc / "thong_ke.csv"

    # Resume
    if file_cp.exists():

        cp = doc_json(file_cp)

        assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
        assert cp["NST"] == nst
        assert cp["Fold"] == fold
        assert cp["Cap"] == cap
        assert cp["So_cau_hinh"] == 27
        assert cp["So_ca_the"] == len(tap_mau)
        assert cp["So_SNP_union_top1"] == len(df)

        assert cp["Muc_top"] == cac_muc

        assert cp["Cau_hinh_LD"] == [
            list(c) for c in cac_cau_hinh
        ]

        for nhom in [
            "SHA256_nguon",
            "SHA256_script",
            "SHA256_dau_ra"
        ]:
            kiem_tra_hash(
                cp[nhom], {}
            )

        for ten, ma_bam in nguon.items():
            assert (
                cp["SHA256_nguon"][ten]
                == ma_bam
            ), ten

        kiem_tra_file(
            file_snp_giu,
            cp["SHA256_dau_ra"],
            {}
        )

        kiem_tra_file(
            file_ket_qua,
            cp["SHA256_dau_ra"],
            {}
        )

        print(
            f"chr{nst} Fold {fold} {cap}: "
            "Đã kiểm chứng"
        )

        return cp["So_cau_hinh_khop_pilot"]

    df = df.copy()

    df["POS"] = [
        thong_tin[vid][0]
        for vid in df["VariantID"]
    ]

    df = df.sort_values(
        ["POS", "VariantID"]
    ).reset_index(drop=True)

    ids = df["VariantID"].to_numpy()
    vi_tri = df["POS"].to_numpy(dtype=np.int64)

    assert (np.diff(vi_tri) > 0).all()

    so_snp = len(df)
    so_mau = len(tap_mau)

    genotype, lenh, cac_file = xuat_genotype(
        pfile,
        ids,
        tap_mau,
        thong_tin,
        thu_muc
    )

    ac = genotype.sum(
        axis=1,
        dtype=np.int64
    )

    mac = np.minimum(
        ac, 2 * so_mau - ac
    )

    assert (mac >= 0).all()
    assert (mac <= so_mau).all()

    # Tất cả ứng viên phải đa hình
    assert (mac > 0).all()

    if cap in ["5", "26"]:
        assert (mac >= 5).all()

    df["MAC"] = mac

    x, da_hinh = chuan_hoa_genotype(
        genotype
    )

    del genotype

    assert da_hinh.all()

    mac_thap = mac < 5

    muc_top = df[[
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]].to_numpy()

    assert np.isin(
        muc_top, [0, 1, 5, 10]
    ).all()

    assert (muc_top > 0).any(axis=1).all()

    ket_qua = []

    for muc in cac_muc:

        # Tập Top riêng của từng phương pháp
        mask_top = (
            (muc_top > 0)
            & (muc_top <= muc)
        )

        # Union của mức Top đang khảo sát
        mask_union = mask_top.any(axis=1)

        chi_so = np.flatnonzero(mask_union)

        n = len(chi_so)

        assert n <= so_snp

        ids_muc = ids[chi_so]
        pos_muc = vi_tri[chi_so]

        if mask_union.all():
            x_muc = x
        else:
            x_muc = x[chi_so]

        for pp_i, pp in enumerate(phuong_phap):

            diem = df[
                f"{pp}_{cap}"
            ].to_numpy()[chi_so]

            assert np.isfinite(diem).all()
            assert (diem >= 0).all()

            thu_tu = np.lexsort(
                (ids_muc, -diem)
            )

            for cua_so, nguong in cac_cau_hinh:

                giu_muc, so_cap_tinh = (
                    greedy_truc_tiep(
                        x_muc,
                        pos_muc,
                        thu_tu,
                        cua_so,
                        nguong
                    )
                )

                # Ánh xạ về Union Top 1%
                giu = np.zeros(
                    so_snp,
                    dtype=bool
                )

                giu[chi_so] = giu_muc

                assert not (
                    giu & ~mask_union
                ).any()

                so_giu = int(giu.sum())

                # Khôi phục kết quả Top riêng
                top = mask_top[:, pp_i]

                giu_top = giu & top

                so_giu_top = int(
                    giu_top.sum()
                )

                so_top = int(top.sum())

                assert (
                    so_giu_top <= so_giu <= n
                )

                assert so_giu_top <= so_top

                ten = (
                    f"Giu_top{muc}_{pp}_"
                    f"{cua_so}kb_r2_{nguong}"
                )

                df[ten] = giu

                ket_qua.append({
                    "NST": nst,
                    "Fold": fold,
                    "Cap": cap,
                    "Top_pct": muc / 10,
                    "Phuong_phap": pp,
                    "Cua_so_kb": cua_so,
                    "Nguong_r2": nguong,
                    "So_SNP_union": n,
                    "So_SNP_top_rieng": so_top,
                    "Giu_union": so_giu,
                    "Giu_top_rieng": so_giu_top,
                    "Bo_sung_ngoai_top": (
                        so_giu - so_giu_top
                    ),
                    "MAC_1_4_ban_dau": int(
                        (mask_union & mac_thap).sum()
                    ),
                    "Giu_MAC_1_4": int(
                        (giu & mac_thap).sum()
                    ),
                    "Giu_top_MAC_1_4": int(
                        (giu_top & mac_thap).sum()
                    ),
                    "So_cap_tinh": so_cap_tinh,
                    "Giam_union_pct": (
                        100 * (1 - so_giu / n)
                        if n else 0.0
                    ),
                    "Giam_top_pct": (
                        100 * (1 - so_giu_top / so_top)
                        if so_top else 0.0
                    )
                })

        del x_muc

    del x

    df_ket_qua = pd.DataFrame(ket_qua)

    assert len(df_ket_qua) == 27

    # Đối chiếu chính xác pilot Local
    so_khop_pilot = 0

    if nst == 22 and fold == 1:
        if cap not in ["5", "26"]:

            so_khop_pilot = kiem_tra_pilot_local(
                df, cap, cp_local, nguon
            )

            assert so_khop_pilot == 9

    luu_csv(df, file_snp_giu)
    luu_csv(df_ket_qua, file_ket_qua)

    cac_file.extend([
        file_snp_giu,
        file_ket_qua
    ])

    ghi_json(
        file_cp,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "NST": nst,
            "Fold": fold,
            "Cap": cap,
            "So_ca_the": so_mau,
            "So_SNP_union_top1": so_snp,
            "So_SNP_MAC_1_4": int(
                mac_thap.sum()
            ),
            "So_cau_hinh": len(df_ket_qua),
            "So_cau_hinh_khop_pilot": so_khop_pilot,
            "Muc_top": cac_muc,
            "Cau_hinh_LD": [
                list(c) for c in cac_cau_hinh
            ],
            "Loc_lai_MAC_local": False,
            "Ap_dung_bo_loc_chinh_thuc": False,
            "Lenh_PLINK": lenh,
            "SHA256_nguon": nguon,
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve(),
                file_greedy
            ]),
            "SHA256_dau_ra": bam_cac_file(
                cac_file
            )
        }
    )

    print(
        f"chr{nst} Fold {fold} {cap}: "
        f"{so_snp} SNP, 27 cấu hình, "
        f"MAC 1-4 = {int(mac_thap.sum())}",
        flush=True
    )

    return so_khop_pilot


def main():
    args = sys.argv[1:]

    if len(args) not in [2, 3]:
        raise SystemExit(
            "Cách chạy: "
            "python ld_pruning_toan_genome.py "
            "<Fold> <NST hoặc all> [Cap]"
        )

    fold = int(args[0])

    assert 1 <= fold <= 5

    if args[1] == "all":
        cac_nst = list(range(1, 23))
    else:
        nst = int(args[1])

        assert 1 <= nst <= 22

        cac_nst = [nst]

    if len(args) == 3:
        assert args[2] in cac_cap

        cap_can_chay = [args[2]]
    else:
        cap_can_chay = cac_cap

    nguon_chung = {}

    # Kiểm tra checkpoint xếp hạng
    thu_muc_ung_vien = (
        aim / f"ung_vien_genome/fold{fold}"
    )

    file_cp_ung_vien = (
        thu_muc_ung_vien / "checkpoint.json"
    )

    cp_uv = doc_json(file_cp_ung_vien)

    assert cp_uv["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp_uv["Fold"] == fold
    assert cp_uv["Xep_hang_toan_genome"] is True
    assert cp_uv["Top_pct"] == [0.1, 0.5, 1.0]

    kiem_tra_hash(
        cp_uv["SHA256_script"],
        nguon_chung
    )

    nguon_chung[
        ten_file(file_cp_ung_vien)
    ] = lay_hash(file_cp_ung_vien)

    # Kiểm tra QC và CV
    for file in [file_khoa, file_cv]:
        kiem_tra_file(
            file,
            cp_uv["SHA256_nguon"],
            nguon_chung
        )

    khoa = doc_json(file_khoa)
    qc = khoa["QC_genome"]

    assert qc["Trang_thai"] == "DA_CO_DINH"
    assert qc["MAC_toi_thieu"] == 5

    file_cp_mac_fold = (
        dau_ra / f"tong_hop_maf_mac_fold{fold}.json"
    )

    kiem_tra_file(
        file_cp_mac_fold,
        qc["SHA256_bao_cao"],
        nguon_chung
    )

    cp_mac_fold = doc_json(file_cp_mac_fold)

    assert cp_mac_fold["Fold"] == fold

    # Kiểm tra thuật toán Greedy
    file_cp_greedy = (
        thu_muc_greedy / "checkpoint.json"
    )

    cp_greedy = doc_json(file_cp_greedy)

    assert (
        cp_greedy["So_cau_hinh_khop_hoan_toan"]
        == 27
    )

    kiem_tra_file(
        file_greedy,
        cp_greedy["SHA256_script"],
        nguon_chung
    )

    # Kiểm tra checkpoint Local
    file_cp_local = (
        thu_muc_local / "checkpoint.json"
    )

    cp_local = doc_json(file_cp_local)

    assert cp_local["Trang_thai"] == "DA_KIEM_CHUNG"

    assert (
        cp_local["So_cau_hinh_khop_hoan_toan"]
        == 45
    )

    kiem_tra_file(
        file_cp_greedy,
        cp_local["SHA256_nguon"],
        nguon_chung
    )

    kiem_tra_file(
        file_greedy,
        cp_local["SHA256_script"],
        nguon_chung
    )

    nguon_chung[
        ten_file(file_cp_local)
    ] = lay_hash(file_cp_local)

    # Mẫu Training
    cv = pd.read_csv(file_cv)

    assert cv["SampleID"].is_unique

    mau = cv.loc[
        cv["CV_Fold"] != fold
    ]

    assert len(mau) == cp_mac_fold["So_ca_the"]

    cac_nhom_mau = {
        cap: set(mau["SampleID"])
        for cap in ["5", "26"]
    }

    for sp in cac_cap[2:]:
        cac_nhom_mau[sp] = set(
            mau.loc[
                mau["Superpopulation"] == sp,
                "SampleID"
            ]
        )

    assert sum(
        len(cac_nhom_mau[sp])
        for sp in cac_cap[2:]
    ) == len(mau)

    assert all(
        len(tap) > 0
        for tap in cac_nhom_mau.values()
    )

    so_to_hop = 0
    tong_khop_pilot = 0

    for nst in cac_nst:

        nguon_nst = dict(nguon_chung)

        pfile = genome / f"chr{nst}_train_gon"

        file_cp_mac = (
            dau_ra / f"chr{nst}_fold{fold}_checkpoint.json"
        )

        kiem_tra_file(
            file_cp_mac,
            cp_mac_fold["SHA256_checkpoint_NST"],
            nguon_nst
        )

        cp_mac = doc_json(file_cp_mac)

        assert cp_mac["NST"] == nst
        assert cp_mac["Fold"] == fold
        assert cp_mac["So_ca_the"] == len(mau)

        for file in [
            plink,
            pfile.with_suffix(".pgen"),
            pfile.with_suffix(".pvar"),
            pfile.with_suffix(".psam")
        ]:
            kiem_tra_file(
                file,
                cp_mac["SHA256_dau_vao"],
                nguon_nst
            )

        # Kiểm tra nguồn điểm AIM
        thu_muc_diem = aim / "diem_aim"

        file_cp_diem = (
            thu_muc_diem
            / f"chr{nst}_fold{fold}_checkpoint.json"
        )

        kiem_tra_file(
            file_cp_diem,
            cp_uv["SHA256_nguon"],
            nguon_nst
        )

        cp_diem = doc_json(file_cp_diem)

        assert cp_diem["NST"] == nst
        assert cp_diem["Fold"] == fold

        file_snp = goc / cp_diem["Thu_tu_SNP"]

        file_diem = (
            thu_muc_diem
            / f"chr{nst}_fold{fold}_diem_aim.npy"
        )

        for file in [file_snp, file_diem]:
            kiem_tra_file(
                file,
                cp_uv["SHA256_nguon"],
                nguon_nst
            )

        ds_snp = pd.read_csv(
            file_snp,
            header=None,
            names=["VariantID"],
            dtype=str
        )["VariantID"].to_numpy()

        mang_diem = np.load(
            file_diem,
            mmap_mode="r",
            allow_pickle=False
        )

        assert len(ds_snp) == cp_diem["So_SNP"]

        assert mang_diem.shape == (
            len(ds_snp), 21
        )

        assert mang_diem.dtype == np.float64

        cac_df = {}
        cac_nguon_cap = {}

        tap_id = set()

        for cap in cap_can_chay:

            nguon = dict(nguon_nst)

            file = (
                thu_muc_ung_vien
                / cap
                / f"chr{nst}.csv"
            )

            kiem_tra_file(
                file,
                cp_uv["SHA256_dau_ra"],
                nguon
            )

            df = pd.read_csv(
                file,
                float_precision="round_trip"
            )

            assert df["VariantID"].is_unique
            assert (df["NST"] == nst).all()

            dong_qc = df["Dong_QC"].to_numpy(
                dtype=np.int64
            )

            assert (dong_qc >= 0).all()

            assert (
                dong_qc < len(ds_snp)
            ).all()

            assert np.array_equal(
                ds_snp[dong_qc],
                df["VariantID"].to_numpy()
            )

            for pp in phuong_phap:
                ten = f"{pp}_{cap}"

                i = cp_diem["Cot_diem"].index(ten)

                assert np.array_equal(
                    df[ten].to_numpy(),
                    mang_diem[dong_qc, i]
                )

            cac_df[cap] = df

            cac_nguon_cap[cap] = nguon

            tap_id.update(df["VariantID"])

        del mang_diem
        del ds_snp

        # Đọc PVAR một lần cho các cấp
        thong_tin = doc_pvar(
            pfile, tap_id, nst
        )

        for cap in cap_can_chay:

            so_khop = xu_ly(
                nst,
                fold,
                cap,
                cac_df[cap],
                pfile,
                cac_nhom_mau[cap],
                thong_tin,
                cac_nguon_cap[cap],
                cp_local
            )

            tong_khop_pilot += so_khop
            so_to_hop += 1

        del cac_df
        del thong_tin

    assert so_to_hop == (
        len(cac_nst) * len(cap_can_chay)
    )

    print("\nSố tổ hợp:", so_to_hop)

    print(
        "Số cấu hình:",
        so_to_hop * 27
    )

    print(
        "Số cấu hình khớp pilot Local:",
        tong_khop_pilot
    )


if __name__ == "__main__":
    main()
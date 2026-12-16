"""
So sánh chiến lược LD pruning trên Union và Top riêng.

1. Tỷ lệ giảm SNP:

    Reduction = (N_initial - N_keep) / N_initial * 100

2. Tỷ lệ giữ SNP thuộc Top ban đầu:

    Retention_top = |Keep giao Top| / |Top| * 100

3. Điểm ancestry trung bình:

    Mean_score = sum(score_i) / N_keep

4. Tỷ lệ tổng điểm còn lại:

    Score_ratio = sum(score_keep) / sum(score_initial)

    Đây chỉ là thống kê tổng điểm, không phải tỷ lệ
    thông tin ancestry độc lập được bảo toàn.

5. Jaccard Similarity:

    J(A, B) = |A giao B| / |A hop B|

Trong đó:
    A: Greedy trên tập Union.
    B: Greedy trên tập Top riêng.
    Top: Tập SNP điểm cao ban đầu của phương pháp.
    Keep: Tập SNP còn lại sau Greedy.

Sử dụng r2 NumPy đã kiểm chứng với PLINK.
Khảo sát 3 cửa sổ và 3 ngưỡng r2.
Không chạy lại PLINK.
Không sử dụng Validation và Test.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

nst = 22
fold = 1

aim = goc / "data/processed/aim_selection"

thu_muc = aim / f"ld/chr{nst}_fold{fold}_v2"

file_cp = thu_muc / "checkpoint_ld.json"

cp = doc_json(file_cp)

assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
assert cp["NST"] == nst
assert cp["Fold"] == fold

assert cp["Kiem_tra_toan_bo_cap"] is True
assert cp["Greedy_khao_sat"] is True

# Kiểm tra nguồn dữ liệu và kết quả
hash_nguon = {}

for nhom in [
    "SHA256_nguon",
    "SHA256_script",
    "SHA256_dau_ra"
]:
    for ten, ma_bam in cp[nhom].items():
        if ten not in hash_nguon:
            hash_nguon[ten] = tinh_sha256(
                goc / ten
            )

        assert hash_nguon[ten] == ma_bam, ten


file_ung_vien = thu_muc / "ung_vien_top1.csv"

file_ld = thu_muc / "ld_gop_da_kiem_chung.csv"

file_luoi = thu_muc / "khao_sat_luoi_ld.csv"

for file in [
    file_ung_vien, file_ld, file_luoi
]:
    assert file.relative_to(goc).as_posix() in (
        cp["SHA256_dau_ra"]
    )

ung_vien = pd.read_csv(
    file_ung_vien,
    float_precision="round_trip"
)

ld = pd.read_csv(
    file_ld,
    float_precision="round_trip"
)

luoi_cu = pd.read_csv(file_luoi)

ids = ung_vien["VariantID"].to_numpy()

vi_tri = ung_vien["POS"].to_numpy()

so_snp = len(ids)

assert so_snp == cp["Union"]
assert ung_vien["VariantID"].is_unique

chi_so = {
    vid: i for i, vid in enumerate(ids)
}

assert ld["ID_A"].isin(ids).all()
assert ld["ID_B"].isin(ids).all()

cap_a = ld["ID_A"].map(chi_so).to_numpy(
    dtype=np.int64
)

cap_b = ld["ID_B"].map(chi_so).to_numpy(
    dtype=np.int64
)

assert (cap_a != cap_b).all()

khoang_cach = np.abs(
    vi_tri[cap_a] - vi_tri[cap_b]
)

assert (khoang_cach <= 500000).all()

r2 = ld["R2_numpy"].to_numpy()

assert np.isfinite(r2).all()
assert ((r2 >= 0) & (r2 <= 1)).all()

assert cp["R2_bao_cao"] < min(cp["Nguong_r2"])

phuong_phap = ["GST_5", "In_5", "MI_5"]

cac_cua_so = cp["Cua_so_kb"]
cac_nguong = cp["Nguong_r2"]

tap_union = np.ones(
    so_snp,
    dtype=bool
)

tap_top = {}

for pp in phuong_phap:
    cot = ung_vien[f"Top_{pp}"]

    assert pd.api.types.is_bool_dtype(cot)

    tap_top[pp] = cot.to_numpy()

    assert int(tap_top[pp].sum()) == (
        cp["So_SNP_top"][pp]
    )


def greedy(do_thi, diem, tap_ban_dau):
    thu_tu = np.lexsort((ids, -diem))

    bi_chan = ~tap_ban_dau.copy()

    giu = np.zeros(
        so_snp,
        dtype=bool
    )

    for i in thu_tu:
        if bi_chan[i]:
            continue

        giu[i] = True
        bi_chan[i] = True

        hang_xom = do_thi.indices[
            do_thi.indptr[i]:
            do_thi.indptr[i + 1]
        ]

        bi_chan[hang_xom] = True

    assert bi_chan.all()
    assert not (giu & ~tap_ban_dau).any()

    return giu


ket_qua = []

for cua_so in cac_cua_so:
    for nguong in cac_nguong:

        mask = (
            (khoang_cach <= cua_so * 1000)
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

        # Đối chiếu lưới LD đã tính
        dong_cu = luoi_cu.loc[
            (luoi_cu["Cua_so_kb"] == cua_so)
            & (luoi_cu["Nguong_r2"] == nguong)
        ]

        assert len(dong_cu) == 1

        dong_cu = dong_cu.iloc[0]

        assert len(a) == dong_cu["So_cap_LD"]

        for pp in phuong_phap:
            diem = ung_vien[pp].to_numpy()

            assert np.isfinite(diem).all()
            assert (diem >= 0).all()

            top = tap_top[pp]

            # A: Pruning trên Union
            giu_union = greedy(
                do_thi, diem, tap_union
            )

            # B: Pruning trên Top riêng
            giu_top = greedy(
                do_thi, diem, top
            )

            assert not (
                giu_union[a] & giu_union[b]
            ).any()

            assert not (
                giu_top[a] & giu_top[b]
            ).any()

            n_union = int(giu_union.sum())
            n_top = int(giu_top.sum())

            assert n_union == dong_cu[f"Giu_{pp}"]

            # Top riêng là phần đầu của thứ tự ưu tiên
            assert np.array_equal(
                giu_union & top,
                giu_top
            )

            giao = int(
                (giu_union & giu_top).sum()
            )

            hop = int(
                (giu_union | giu_top).sum()
            )

            so_top = int(top.sum())

            ket_qua.append({
                "Cua_so_kb": cua_so,
                "Nguong_r2": nguong,
                "Phuong_phap": pp,
                "So_SNP_union_ban_dau": so_snp,
                "So_SNP_top_ban_dau": so_top,
                "Giu_union": n_union,
                "Giu_top_rieng": n_top,
                "Bo_sung_ngoai_top": int(
                    (giu_union & ~top).sum()
                ),
                "Giam_union_pct": (
                    100 * (1 - n_union / so_snp)
                ),
                "Giam_top_pct": (
                    100 * (1 - n_top / so_top)
                ),
                "Retention_top_pct": (
                    100 * n_top / so_top
                ),
                "Mean_score_union": float(
                    diem[giu_union].mean()
                ),
                "Mean_score_top": float(
                    diem[giu_top].mean()
                ),
                "Tong_diem_union": float(
                    diem[giu_union].sum()
                ),
                "Tong_diem_top": float(
                    diem[giu_top].sum()
                ),
                "Giao": giao,
                "Hop": hop,
                "Jaccard": giao / hop
            })

df = pd.DataFrame(ket_qua)

assert len(df) == 27

file_ket_qua = (
    thu_muc / "so_sanh_chien_luoc_ld.csv"
)

file_tam = file_ket_qua.with_name(
    file_ket_qua.name + ".tmp"
)

df.to_csv(file_tam, index=False)
file_tam.replace(file_ket_qua)

ghi_json(
    thu_muc / "chien_luoc_ld_checkpoint.json",
    {
        "NST": nst,
        "Fold": fold,
        "So_SNP_union": so_snp,
        "So_cau_hinh": len(df),
        "Doi_chieu_luoi_cu": True,
        "Top_rieng_la_tap_con": True,
        "Ap_dung_bo_loc_chinh_thuc": False,
        "SHA256_nguon": bam_cac_file([
            file_cp,
            file_ung_vien,
            file_ld,
            file_luoi
        ]),
        "SHA256_script": bam_cac_file([
            Path(__file__).resolve()
        ]),
        "SHA256_dau_ra": bam_cac_file([
            file_ket_qua
        ])
    }
)

print("Số cấu hình:", len(df))

print(
    df[[
        "Cua_so_kb",
        "Nguong_r2",
        "Phuong_phap",
        "Giu_union",
        "Giu_top_rieng",
        "Bo_sung_ngoai_top",
        "Jaccard"
    ]].round(6).to_string(index=False)
)
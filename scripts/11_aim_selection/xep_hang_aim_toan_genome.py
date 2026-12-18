"""
Xác định các tập AIM điểm cao trên toàn genome.

Số SNP mục tiêu:

    k = ceil(N * ty_le / 100)

Ngưỡng lựa chọn:

    t = Điểm của SNP đứng thứ k

    Top = {SNP_i : score_i >= t và score_i > 0}

Kết hợp phương pháp:

    Union = GST hop In hop MI

    Majority = SNP thuộc ít nhất 2 tập Top

    Intersection = GST giao In giao MI

Trong đó:
    N: Tổng số SNP sau QC của fold.
    k: Số SNP mục tiêu.
    t: Ngưỡng điểm ancestry.
    score_i: Điểm ancestry của SNP i.

Giữ toàn bộ SNP đồng điểm tại ranh giới.
Nếu số SNP điểm dương nhỏ hơn k, giữ toàn bộ
SNP điểm dương, không bổ sung SNP điểm 0.

Khảo sát Top 0.1%, 0.5%, 1%.

Muc_top được mã hóa:
    1: Thuộc Top 0.1%.
    5: Thuộc Top 0.5% nhưng không thuộc Top 0.1%.
    10: Thuộc Top 1% nhưng không thuộc Top 0.5%.
    0: Không thuộc Top 1%.

Dong_QC: Chỉ số dòng bắt đầu từ 0 trong danh sách
SNP sau QC và mảng điểm của NST tương ứng.

Xét điểm trên toàn bộ 22 NST của từng fold.
Không sử dụng Validation và Test.
Chưa thực hiện LD pruning.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "10_qc_genome")
)

from kiem_tra_maf_mac import (
    goc, doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)

aim = goc / "data/processed/aim_selection"
thu_muc_diem = aim / "diem_aim"

cac_cap = [
    "5", "26", "AFR", "AMR",
    "EAS", "EUR", "SAS"
]

phuong_phap = ["GST", "In", "MI"]

# Tỷ lệ tính theo phần nghìn
cac_muc = [1, 5, 10]

hash_nguon = {}


def kiem_tra_file(file, ds):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    assert hash_nguon[ten] == ds[ten], ten


def luu_csv(df, file):
    file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(file_tam, index=False)

    file_tam.replace(file)


def tim_nguong(diem, cac_k):
    so_snp = len(diem)

    so_duong = int(
        (diem > 0).sum()
    )

    if so_duong == 0:
        return (
            so_duong,
            {muc: None for muc in cac_muc}
        )

    vi_tri = [
        so_snp - min(cac_k[muc], so_duong)
        for muc in cac_muc
    ]

    # Tìm đồng thời các ngưỡng cần thiết
    mang = np.partition(
        diem,
        sorted(set(vi_tri))
    )

    nguong = {
        muc: float(mang[i])
        for muc, i in zip(cac_muc, vi_tri)
    }

    assert (
        nguong[1] >= nguong[5] >= nguong[10] > 0
    )

    return so_duong, nguong


def main():
    fold = int(sys.argv[1]) if len(sys.argv) == 2 else 1

    assert 1 <= fold <= 5

    thu_muc = aim / f"ung_vien_genome/fold{fold}"

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_cp = thu_muc / "checkpoint.json"

    if file_cp.exists():
        raise SystemExit(
            "Checkpoint đã tồn tại. Không ghi đè kết quả."
        )

    file_tong_hop = (
        thu_muc_diem / "tong_hop_genome.json"
    )

    cp = doc_json(file_tong_hop)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["So_to_hop"] == 110
    assert cp["MAC_toi_thieu"] == 5

    cot_diem = [
        f"{pp}_{cap}"
        for cap in cac_cap
        for pp in phuong_phap
    ]

    assert cp["Cot_diem"] == cot_diem

    # Kiểm tra nguồn chung
    for ten in cp["SHA256_nguon"]:
        kiem_tra_file(
            goc / ten,
            cp["SHA256_nguon"]
        )

    hash_nguon.update(
        bam_cac_file([file_tong_hop])
    )

    # Xác định cấu trúc dữ liệu toàn genome
    cac_nst = []

    vi_tri = 0

    for nst in range(1, 23):

        file_cp_nst = (
            thu_muc_diem
            / f"chr{nst}_fold{fold}_checkpoint.json"
        )

        kiem_tra_file(
            file_cp_nst,
            cp["SHA256_checkpoint"]
        )

        cp_nst = doc_json(file_cp_nst)

        assert cp_nst["NST"] == nst
        assert cp_nst["Fold"] == fold
        assert cp_nst["Cot_diem"] == cot_diem

        file_diem = (
            thu_muc_diem
            / f"chr{nst}_fold{fold}_diem_aim.npy"
        )

        file_snp = goc / cp_nst["Thu_tu_SNP"]

        kiem_tra_file(
            file_diem,
            cp["SHA256_mang_diem"]
        )

        kiem_tra_file(
            file_snp,
            cp["SHA256_danh_sach_SNP"]
        )

        so_snp = cp_nst["So_SNP"]

        mang = np.load(
            file_diem,
            mmap_mode="r",
            allow_pickle=False
        )

        assert mang.shape == (so_snp, 21)
        assert mang.dtype == np.float64

        del mang

        cac_nst.append({
            "NST": nst,
            "So_SNP": so_snp,
            "Bat_dau": vi_tri,
            "Ket_thuc": vi_tri + so_snp,
            "File_diem": file_diem,
            "File_snp": file_snp
        })

        vi_tri += so_snp

    tong_snp = vi_tri

    assert tong_snp == cp["So_SNP_theo_fold"][str(fold)]

    # ceil(N * muc / 1000)
    cac_k = {
        muc: (tong_snp * muc + 999) // 1000
        for muc in cac_muc
    }

    cac_file_dau_ra = []

    ket_qua_top = []
    ket_qua_ket_hop = []
    ket_qua_nst = []

    # Xử lý từng cấp phân loại
    for cap in cac_cap:

        cac_cot = [
            cot_diem.index(f"{pp}_{cap}")
            for pp in phuong_phap
        ]

        diem = np.empty(
            (3, tong_snp),
            dtype=np.float64
        )

        # Gộp điểm của 22 NST
        for tt in cac_nst:

            a = tt["Bat_dau"]
            b = tt["Ket_thuc"]

            mang = np.load(
                tt["File_diem"],
                mmap_mode="r",
                allow_pickle=False
            )

            diem[:, a:b] = mang[:, cac_cot].T

            del mang

        assert np.isfinite(diem).all()
        assert (diem >= 0).all()

        nguong = {}
        so_duong = {}

        for i, pp in enumerate(phuong_phap):

            so_duong[pp], nguong[pp] = tim_nguong(
                diem[i],
                cac_k
            )

        dem_top = np.zeros(
            (3, 3),
            dtype=np.int64
        )

        dem_ket_hop = np.zeros(
            (3, 3),
            dtype=np.int64
        )

        # Lưu ứng viên riêng từng NST
        for tt in cac_nst:

            nst = tt["NST"]
            a = tt["Bat_dau"]
            b = tt["Ket_thuc"]

            diem_nst = diem[:, a:b]

            muc_top = np.zeros(
                (3, tt["So_SNP"]),
                dtype=np.uint8
            )

            for i, pp in enumerate(phuong_phap):

                # Gán từ mức rộng đến mức hẹp
                for muc in reversed(cac_muc):

                    t = nguong[pp][muc]

                    if t is None:
                        continue

                    mask = (
                        (diem_nst[i] >= t)
                        & (diem_nst[i] > 0)
                    )

                    muc_top[i, mask] = muc

            # Thống kê từng mức Top
            for j, muc in enumerate(cac_muc):

                mask = (
                    (muc_top > 0)
                    & (muc_top <= muc)
                )

                so_top = mask.sum(axis=1)

                dem_top[:, j] += so_top

                so_pp = mask.sum(axis=0)

                union = int((so_pp >= 1).sum())
                majority = int((so_pp >= 2).sum())
                intersection = int((so_pp == 3).sum())

                dem_ket_hop[j] += [
                    union, majority, intersection
                ]

                ket_qua_nst.append({
                    "Cap": cap,
                    "NST": nst,
                    "Top_pct": muc / 10,
                    "GST": int(so_top[0]),
                    "In": int(so_top[1]),
                    "MI": int(so_top[2]),
                    "Union": union,
                    "Majority": majority,
                    "Intersection": intersection
                })

            # Chỉ lưu Union Top 1%
            giu = (muc_top > 0).any(axis=0)

            dong_qc = np.flatnonzero(giu)

            ds_snp = pd.read_csv(
                tt["File_snp"],
                header=None,
                names=["VariantID"],
                dtype=str
            )

            assert len(ds_snp) == tt["So_SNP"]

            df = pd.DataFrame({
                "NST": nst,
                "Dong_QC": dong_qc,
                "VariantID": (
                    ds_snp["VariantID"]
                    .to_numpy()[giu]
                )
            })

            assert df["VariantID"].is_unique

            for i, pp in enumerate(phuong_phap):

                df[f"{pp}_{cap}"] = (
                    diem_nst[i, giu]
                )

                df[f"Muc_top_{pp}"] = (
                    muc_top[i, giu]
                )

            file_ung_vien = (
                thu_muc / cap / f"chr{nst}.csv"
            )

            luu_csv(df, file_ung_vien)

            cac_file_dau_ra.append(
                file_ung_vien
            )

            del diem_nst
            del muc_top
            del ds_snp
            del df

        # Tổng hợp kết quả toàn genome
        for i, pp in enumerate(phuong_phap):

            for j, muc in enumerate(cac_muc):

                so_thuc_te = int(
                    dem_top[i, j]
                )

                assert so_thuc_te >= min(
                    cac_k[muc],
                    so_duong[pp]
                )

                assert so_thuc_te <= so_duong[pp]

                ket_qua_top.append({
                    "Cap": cap,
                    "Phuong_phap": pp,
                    "Top_pct": muc / 10,
                    "So_SNP_muc_tieu": cac_k[muc],
                    "So_SNP_diem_duong": so_duong[pp],
                    "Nguong_diem": nguong[pp][muc],
                    "So_SNP_thuc_te": so_thuc_te
                })

        for j, muc in enumerate(cac_muc):

            union, majority, intersection = (
                map(int, dem_ket_hop[j])
            )

            gst, in_score, mi = (
                map(int, dem_top[:, j])
            )

            assert (
                intersection
                <= majority
                <= union
            )

            assert (
                gst + in_score + mi
                == union + majority + intersection
            )

            ket_qua_ket_hop.append({
                "Cap": cap,
                "Top_pct": muc / 10,
                "GST": gst,
                "In": in_score,
                "MI": mi,
                "Union": union,
                "Majority": majority,
                "Intersection": intersection
            })

        print(
            f"{cap}: Union Top 1% = "
            f"{dem_ket_hop[2, 0]} SNP",
            flush=True
        )

        del diem

    df_top = pd.DataFrame(ket_qua_top)

    df_ket_hop = pd.DataFrame(
        ket_qua_ket_hop
    )

    df_nst = pd.DataFrame(ket_qua_nst)

    assert len(df_top) == 63
    assert len(df_ket_hop) == 21
    assert len(df_nst) == 462

    assert len(cac_file_dau_ra) == 154

    file_top = thu_muc / "nguong_top.csv"

    file_ket_hop = (
        thu_muc / "tong_hop_ung_vien.csv"
    )

    file_nst = (
        thu_muc / "phan_bo_ung_vien_theo_nst.csv"
    )

    luu_csv(df_top, file_top)
    luu_csv(df_ket_hop, file_ket_hop)
    luu_csv(df_nst, file_nst)

    cac_file_dau_ra.extend([
        file_top,
        file_ket_hop,
        file_nst
    ])

    ghi_json(
        file_cp,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "Fold": fold,
            "So_NST": 22,
            "Tong_SNP_sau_QC": tong_snp,
            "So_cap_phan_loai": 7,
            "Top_pct": [
                muc / 10 for muc in cac_muc
            ],
            "Xep_hang_toan_genome": True,
            "Giu_dong_diem": True,
            "Chi_giu_diem_duong": True,
            "Dong_QC_bat_dau_tu": 0,
            "So_file_ung_vien": 154,
            "Da_LD_pruning": False,
            "Ap_dung_bo_loc_chinh_thuc": False,
            "SHA256_nguon": hash_nguon,
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve()
            ]),
            "SHA256_dau_ra": bam_cac_file(
                cac_file_dau_ra
            )
        }
    )

    print("\nSố SNP sau QC:", tong_snp)

    print(
        df_ket_hop.to_string(index=False)
    )


if __name__ == "__main__":
    main()
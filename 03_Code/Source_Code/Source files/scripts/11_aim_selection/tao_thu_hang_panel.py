"""
Xây dựng thứ hạng panel AIM sau LD pruning.

1. Thứ tự ưu tiên:

    score_1 >= score_2 >= ... >= score_n

    Nếu đồng điểm, sắp xếp theo VariantID.

2. Thứ hạng:

    rank_i = 0 nếu SNP i không được giữ.

    rank_i = j nếu SNP i đứng thứ j
    trong tập SNP được giữ.

3. Panel kích thước k:

    Panel_k = {SNP_i : 1 <= rank_i <= k}

4. Khôi phục Top riêng:

    Keep_top = Keep_union giao Top_method

    Keep_top là phần đầu của thứ hạng Keep_union
    khi sử dụng cùng phương pháp ưu tiên.

5. Tính chất lồng nhau:

    Panel_k1 là tập con của Panel_k2
    nếu k1 <= k2 trong cùng cấu hình.

Trong đó:
    score_i: Điểm ancestry của SNP i.
    rank_i: Thứ hạng sau LD pruning.
    k: Số SNP của panel cần khảo sát.

Mỗi Fold-Cap có:
    3 mức Top * 3 phương pháp * 3 cấu hình LD
    = 27 mảng thứ hạng.

Hai chiến lược Union và Top riêng dùng chung
mảng thứ hạng nhưng có giới hạn số SNP khác nhau.

Lưu thứ hạng bằng uint32.
Không sử dụng Validation và Test.
Không lựa chọn kích thước panel cuối cùng.
"""

from pathlib import Path
from itertools import product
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

thu_muc_ld = aim / "ld_genome"

thu_muc_tong_hop = thu_muc_ld / "tong_hop"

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

hash_da_kiem_tra = {}


def kiem_tra_file(file, ds, nguon):
    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    if ten not in hash_da_kiem_tra:
        hash_da_kiem_tra[ten] = tinh_sha256(file)

    assert hash_da_kiem_tra[ten] == ds[ten], ten

    nguon[ten] = hash_da_kiem_tra[ten]


def luu_csv(df, file):
    file_tam = file.with_name(file.name + ".tmp")

    df.to_csv(file_tam, index=False)
    file_tam.replace(file)


def luu_npy(mang, file):
    file_tam = file.with_name(file.name + ".tmp")

    with file_tam.open("wb") as f:
        np.save(f, mang, allow_pickle=False)

    file_tam.replace(file)


def tao_thu_hang(
    fold, cap, cp_tong_hop,
    bang_panel, nguon_chung
):
    thu_muc = (
        aim / f"panel_ung_vien/fold{fold}/{cap}"
    )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_checkpoint = thu_muc / "checkpoint.json"

    if file_checkpoint.exists():
        raise SystemExit(
            f"Fold {fold} {cap}: checkpoint đã tồn tại."
        )

    nguon = dict(nguon_chung)

    cac_df = []

    # Gộp kết quả của 22 NST
    for nst in range(1, 23):

        thu_muc_nst = (
            thu_muc_ld
            / f"fold{fold}/{cap}/chr{nst}"
        )

        file_cp = thu_muc_nst / "checkpoint.json"

        kiem_tra_file(
            file_cp,
            cp_tong_hop["SHA256_nguon"],
            nguon
        )

        cp = doc_json(file_cp)

        assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
        assert cp["Fold"] == fold
        assert cp["Cap"] == cap
        assert cp["NST"] == nst
        assert cp["So_cau_hinh"] == 27

        file_snp = (
            thu_muc_nst / "danh_sach_snp_giu.csv"
        )

        kiem_tra_file(
            file_snp,
            cp["SHA256_dau_ra"],
            nguon
        )

        kiem_tra_file(
            file_snp,
            cp_tong_hop["SHA256_nguon"],
            nguon
        )

        df = pd.read_csv(
            file_snp,
            float_precision="round_trip"
        )

        assert len(df) == cp["So_SNP_union_top1"]
        assert df["VariantID"].is_unique
        assert (df["NST"] == nst).all()

        cac_df.append(df)

    df = pd.concat(
        cac_df,
        ignore_index=True
    )

    del cac_df

    so_snp = len(df)

    assert df["VariantID"].is_unique
    assert (df["MAC"] >= 5).all()

    assert so_snp < np.iinfo(np.uint32).max

    ids = df["VariantID"].to_numpy()

    muc_top = df[[
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]].to_numpy()

    assert np.isin(
        muc_top, [0, 1, 5, 10]
    ).all()

    assert (muc_top > 0).any(axis=1).all()

    # Xếp thứ tự toàn genome theo từng phương pháp
    cac_diem = {}
    cac_thu_tu = {}

    for pp in phuong_phap:

        diem = df[f"{pp}_{cap}"].to_numpy()

        assert np.isfinite(diem).all()
        assert (diem >= 0).all()

        cac_diem[pp] = diem

        cac_thu_tu[pp] = np.lexsort(
            (ids, -diem)
        )

    # Mỗi dòng là một cấu hình Greedy
    mang_hang = np.zeros(
        (27, so_snp),
        dtype=np.uint32
    )

    ket_qua = []

    dong_mang = 0

    for muc, pp, cau_hinh in product(
        cac_muc,
        phuong_phap,
        cac_cau_hinh
    ):

        cua_so, nguong = cau_hinh

        top = (
            (muc_top > 0)
            & (muc_top <= muc)
        )

        union = top.any(axis=1)

        i = phuong_phap.index(pp)

        top_rieng = top[:, i]

        ten = (
            f"Giu_top{muc}_{pp}_"
            f"{cua_so}kb_r2_{nguong}"
        )

        assert pd.api.types.is_bool_dtype(df[ten])

        giu = df[ten].to_numpy()

        assert not (giu & ~union).any()

        diem = cac_diem[pp]

        thu_tu = cac_thu_tu[pp]

        # Giữ thứ tự ancestry giảm dần
        chi_so_giu = thu_tu[giu[thu_tu]]

        n_union = len(chi_so_giu)

        assert n_union > 0

        hang = mang_hang[dong_mang]

        hang[chi_so_giu] = np.arange(
            1,
            n_union + 1,
            dtype=np.uint32
        )

        assert np.array_equal(
            hang > 0,
            giu
        )

        assert (
            np.diff(diem[chi_so_giu]) <= 0
        ).all()

        # Top riêng phải là phần đầu của Union
        giu_top = giu & top_rieng

        n_top = int(giu_top.sum())

        assert n_top > 0

        assert np.array_equal(
            giu_top,
            (hang > 0) & (hang <= n_top)
        )

        for chien_luoc in ["Union", "Top_rieng"]:

            if chien_luoc == "Union":
                n_ban_dau = int(union.sum())
                n_giu = n_union
            else:
                n_ban_dau = int(top_rieng.sum())
                n_giu = n_top

            chi_so = chi_so_giu[:n_giu]

            diem_giu = diem[chi_so]

            n_duong = int(
                (diem_giu > 0).sum()
            )

            # Đối chiếu báo cáo LD toàn genome
            dong = bang_panel.loc[(
                fold,
                cap,
                muc / 10,
                pp,
                cua_so,
                nguong,
                chien_luoc
            )]

            assert n_ban_dau == (
                dong["So_SNP_ban_dau"]
            )

            assert n_giu == dong["So_SNP_giu"]

            ket_qua.append({
                "Fold": fold,
                "Cap": cap,
                "Dong_mang": dong_mang,
                "Top_pct": muc / 10,
                "Phuong_phap": pp,
                "Cua_so_kb": cua_so,
                "Nguong_r2": nguong,
                "Chien_luoc": chien_luoc,
                "So_SNP_ban_dau": n_ban_dau,
                "So_SNP_giu": n_giu,
                "So_SNP_diem_duong": n_duong,
                "So_SNP_diem_0": n_giu - n_duong,
                "Diem_max": float(diem_giu[0]),
                "Diem_min": float(diem_giu[-1])
            })

        dong_mang += 1

    assert dong_mang == 27

    df_cau_hinh = pd.DataFrame(ket_qua)

    assert len(df_cau_hinh) == 54

    assert not df_cau_hinh.duplicated([
        "Dong_mang", "Chien_luoc"
    ]).any()

    # Giữ bảng SNP và thứ hạng tách riêng
    cot_snp = [
        "NST", "POS", "Dong_QC",
        "VariantID", "MAC"
    ] + [
        f"{pp}_{cap}"
        for pp in phuong_phap
    ] + [
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]

    df_snp = df[cot_snp]

    file_snp = thu_muc / "danh_sach_ung_vien.csv"

    file_hang = thu_muc / "thu_hang_panel.npy"

    file_cau_hinh = thu_muc / "cau_hinh_panel.csv"

    luu_csv(df_snp, file_snp)

    luu_npy(mang_hang, file_hang)

    luu_csv(df_cau_hinh, file_cau_hinh)

    # Kiểm tra thứ tự SNP và mảng sau khi lưu
    snp_doc_lai = pd.read_csv(
        file_snp,
        float_precision="round_trip"
    )

    assert np.array_equal(
        snp_doc_lai["VariantID"].to_numpy(),
        ids
    )

    hang_doc_lai = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    assert hang_doc_lai.shape == (
        27, so_snp
    )

    assert hang_doc_lai.dtype == np.uint32

    assert np.array_equal(
        hang_doc_lai,
        mang_hang
    )

    del hang_doc_lai

    ghi_json(
        file_checkpoint,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "Fold": fold,
            "Cap": cap,
            "So_NST": 22,
            "So_SNP_ung_vien": so_snp,
            "So_mang_thu_hang": 27,
            "So_cau_hinh_panel": 54,
            "Kieu_du_lieu": "uint32",
            "Hang_0_la_SNP_khong_giu": True,
            "Dong_mang_bat_dau_tu": 0,
            "Xep_hang_toan_genome": True,
            "Top_rieng_la_phan_dau_union": True,
            "Co_dinh_kich_thuoc_panel": False,
            "SHA256_nguon": nguon,
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve()
            ]),
            "SHA256_dau_ra": bam_cac_file([
                file_snp,
                file_hang,
                file_cau_hinh
            ])
        }
    )

    print(
        f"Fold {fold} {cap}: "
        f"{so_snp} SNP, "
        f"{len(df_cau_hinh)} cấu hình"
    )

    return df_cau_hinh


def main():

    if len(sys.argv) != 3:
        raise SystemExit(
            "Cách chạy: python tao_thu_hang_panel.py "
            "<Fold> <Cap hoặc all>"
        )

    fold = int(sys.argv[1])

    assert 1 <= fold <= 5

    cap = sys.argv[2]

    if cap == "all":
        cap_can_chay = cac_cap
    else:
        assert cap in cac_cap
        cap_can_chay = [cap]

    file_cp = (
        thu_muc_tong_hop / "checkpoint.json"
    )

    cp = doc_json(file_cp)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["So_to_hop"] == 770
    assert cp["So_luot_greedy"] == 20790
    assert cp["So_cau_hinh_panel"] == 1890

    assert cp["Tong_luot_MAC_0"] == 0
    assert cp["Tong_luot_MAC_1_4"] == 0

    assert cp["Co_dinh_kich_thuoc_panel"] is False

    nguon = bam_cac_file([file_cp])

    file_panel = (
        thu_muc_tong_hop
        / "cau_hinh_panel_theo_fold.csv"
    )

    kiem_tra_file(
        file_panel,
        cp["SHA256_dau_ra"],
        nguon
    )

    bang = pd.read_csv(
        file_panel,
        dtype={"Cap": str}
    )

    assert len(bang) == 1890

    bang = bang.set_index([
        "Fold",
        "Cap",
        "Top_pct",
        "Phuong_phap",
        "Cua_so_kb",
        "Nguong_r2",
        "Chien_luoc"
    ])

    assert bang.index.is_unique

    cac_ket_qua = []

    for cap in cap_can_chay:

        df = tao_thu_hang(
            fold, cap, cp,
            bang, nguon
        )

        cac_ket_qua.append(df)

    df = pd.concat(
        cac_ket_qua,
        ignore_index=True
    )

    print("Số cấu hình panel:", len(df))

    print(
        df.loc[
            (df["Phuong_phap"] == "In")
            & (df["Top_pct"] == 1.0),
            [
                "Cap",
                "Cua_so_kb",
                "Nguong_r2",
                "Chien_luoc",
                "So_SNP_giu",
                "So_SNP_diem_0"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
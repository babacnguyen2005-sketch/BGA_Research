"""
Kiểm tra trùng lặp panel AIM sau LD pruning.

1. Panel kích thước k:

    P(k) = {SNP_i : 1 <= rank_i <= k}

2. Hai panel giống nhau:

    P_A = P_B

    Không phụ thuộc thứ tự SNP trong panel đầy đủ.

3. Độ dài tiền tố chung:

    L = max{k : R_A[1:k] = R_B[1:k]}

    R_A, R_B: Hai danh sách SNP theo thứ hạng.

    L: Số SNP liên tiếp giống nhau từ đầu danh sách.

    Với mọi k <= L:

        P_A(k) = P_B(k)

4. Số cặp cấu hình:

    C(n, 2) = n * (n - 1) / 2

    n = 54 cấu hình trên mỗi Fold-Cap.

    Tổng số cặp:

        35 * C(54, 2) = 50085

Kiểm tra SHA256, thứ hạng, điểm AIM và số SNP.
Dùng SHA256 của tập chỉ số SNP đã sắp xếp để
nhận diện panel đầy đủ trùng lặp.

Chỉ so sánh trong cùng Fold-Cap.
Không sử dụng Validation và Test.
Không loại bỏ cấu hình nghiên cứu.
Không cố định kích thước panel.
"""

from pathlib import Path
from itertools import combinations, product
import hashlib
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

thu_muc_panel = aim / "panel_ung_vien"

thu_muc_ld = aim / "ld_genome/tong_hop"

thu_muc = thu_muc_panel / "tong_hop"

cac_fold = list(range(1, 6))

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

chien_luoc = ["Union", "Top_rieng"]

hash_nguon = {}

cac_file_dau_ra = []

ket_qua_panel = []
ket_qua_cap = []
ket_qua_tong_hop = []


def lay_hash(file):

    ten = file.relative_to(goc).as_posix()

    if ten not in hash_nguon:
        hash_nguon[ten] = tinh_sha256(file)

    return hash_nguon[ten]


def kiem_tra_hash(ds):

    for ten, ma_bam in ds.items():

        assert lay_hash(goc / ten) == ma_bam, ten


def kiem_tra_file(file, ds):

    ten = file.relative_to(goc).as_posix()

    assert ten in ds, ten

    assert lay_hash(file) == ds[ten], ten


def luu_csv(df, ten):

    file = thu_muc / ten

    file_tam = file.with_name(
        file.name + ".tmp"
    )

    df.to_csv(file_tam, index=False)

    file_tam.replace(file)

    cac_file_dau_ra.append(file)


def bam_tap_snp(chi_so):

    # Sắp xếp chỉ số để không phụ thuộc thứ tự panel
    mang = np.asarray(
        np.sort(chi_so),
        dtype="<u4"
    )

    return hashlib.sha256(
        mang.tobytes()
    ).hexdigest()


def do_dai_tien_to(a, b):

    n = min(len(a), len(b))

    khac = a[:n] != b[:n]

    if khac.any():
        return int(np.argmax(khac))

    return n


def kiem_tra_panel(fold, cap, bang_ld, cp_ld):

    thu_muc_to_hop = (
        thu_muc_panel
        / f"fold{fold}"
        / cap
    )

    file_cp = thu_muc_to_hop / "checkpoint.json"

    cp = doc_json(file_cp)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["Fold"] == fold
    assert cp["Cap"] == cap
    assert cp["So_NST"] == 22

    assert cp["So_mang_thu_hang"] == 27
    assert cp["So_cau_hinh_panel"] == 54

    assert cp["Kieu_du_lieu"] == "uint32"

    assert cp["Xep_hang_toan_genome"] is True

    assert cp["Top_rieng_la_phan_dau_union"] is True

    assert cp["Co_dinh_kich_thuoc_panel"] is False

    for nhom in [
        "SHA256_nguon",
        "SHA256_script",
        "SHA256_dau_ra"
    ]:

        kiem_tra_hash(cp[nhom])

    lay_hash(file_cp)

    file_snp = (
        thu_muc_to_hop
        / "danh_sach_ung_vien.csv"
    )

    file_hang = (
        thu_muc_to_hop
        / "thu_hang_panel.npy"
    )

    file_cau_hinh = (
        thu_muc_to_hop
        / "cau_hinh_panel.csv"
    )

    for file in [
        file_snp,
        file_hang,
        file_cau_hinh
    ]:

        kiem_tra_file(
            file,
            cp["SHA256_dau_ra"]
        )

    snp = pd.read_csv(
        file_snp,
        float_precision="round_trip"
    )

    bang = pd.read_csv(
        file_cau_hinh,
        dtype={"Cap": str},
        float_precision="round_trip"
    )

    mang_hang = np.load(
        file_hang,
        mmap_mode="r",
        allow_pickle=False
    )

    so_snp = len(snp)

    assert so_snp == cp["So_SNP_ung_vien"]

    assert snp["VariantID"].is_unique

    assert (snp["MAC"] >= 5).all()

    assert sorted(
        snp["NST"].unique()
    ) == list(range(1, 23))

    assert mang_hang.shape == (
        27, so_snp
    )

    assert mang_hang.dtype == np.uint32

    assert len(bang) == 54

    assert (bang["Fold"] == fold).all()
    assert (bang["Cap"] == cap).all()

    assert not bang.duplicated([
        "Dong_mang",
        "Chien_luoc"
    ]).any()

    # Đối chiếu trực tiếp với Boolean Mask LD
    cac_mask_ld = []

    cot_giu = [
        f"Giu_top{muc}_{pp}_{cua_so}kb_r2_{nguong}"
        for muc, pp, (cua_so, nguong)
        in product(
            cac_muc,
            phuong_phap,
            cac_cau_hinh
        )
    ]

    for nst in range(1, 23):

        file_ld = (
            aim
            / f"ld_genome/fold{fold}/{cap}/chr{nst}"
            / "danh_sach_snp_giu.csv"
        )

        kiem_tra_file(
            file_ld,
            cp_ld["SHA256_nguon"]
        )

        kiem_tra_file(
            file_ld,
            cp["SHA256_nguon"]
        )

        df_ld = pd.read_csv(
            file_ld,
            usecols=["VariantID"] + cot_giu
        )

        cac_mask_ld.append(df_ld)

    mask_ld = pd.concat(
        cac_mask_ld,
        ignore_index=True
    )

    del cac_mask_ld

    ids = snp["VariantID"].to_numpy()

    assert np.array_equal(
        ids,
        mask_ld["VariantID"].to_numpy()
    )

    muc_top = snp[[
        f"Muc_top_{pp}"
        for pp in phuong_phap
    ]].to_numpy()

    assert np.isin(
        muc_top, [0, 1, 5, 10]
    ).all()

    assert (muc_top > 0).any(axis=1).all()

    cac_thu_tu = {}

    for pp in phuong_phap:

        diem = snp[f"{pp}_{cap}"].to_numpy()

        assert np.isfinite(diem).all()
        assert (diem >= 0).all()

        cac_thu_tu[pp] = np.lexsort(
            (ids, -diem)
        )

    danh_sach_hang = {}

    cac_panel = []

    for dong_mang, cau_hinh in enumerate(
        product(
            cac_muc,
            phuong_phap,
            cac_cau_hinh
        )
    ):

        muc, pp, (cua_so, nguong) = cau_hinh

        hang = mang_hang[dong_mang]

        giu = hang > 0

        n_union = int(giu.sum())

        assert n_union > 0

        ten_mask = cot_giu[dong_mang]

        assert pd.api.types.is_bool_dtype(
            mask_ld[ten_mask]
        )

        assert np.array_equal(
            giu,
            mask_ld[ten_mask].to_numpy()
        )

        thu_tu = cac_thu_tu[pp]

        chi_so = thu_tu[giu[thu_tu]]

        assert np.array_equal(
            hang[chi_so],
            np.arange(
                1,
                n_union + 1,
                dtype=np.uint32
            )
        )

        danh_sach_hang[dong_mang] = chi_so

        top = (
            (muc_top > 0)
            & (muc_top <= muc)
        )

        union = top.any(axis=1)

        i = phuong_phap.index(pp)

        top_rieng = top[:, i]

        assert not (giu & ~union).any()

        giu_top = giu & top_rieng

        n_top = int(giu_top.sum())

        assert n_top > 0

        assert np.array_equal(
            giu_top,
            (hang > 0) & (hang <= n_top)
        )

        for cl in chien_luoc:

            dong = bang.loc[
                (bang["Dong_mang"] == dong_mang)
                & (bang["Chien_luoc"] == cl)
            ]

            assert len(dong) == 1

            dong = dong.iloc[0]

            assert dong["Top_pct"] == muc / 10
            assert dong["Phuong_phap"] == pp
            assert dong["Cua_so_kb"] == cua_so
            assert dong["Nguong_r2"] == nguong

            if cl == "Union":

                n = n_union

                n_ban_dau = int(union.sum())

            else:

                n = n_top

                n_ban_dau = int(top_rieng.sum())

            assert n == dong["So_SNP_giu"]

            assert n_ban_dau == (
                dong["So_SNP_ban_dau"]
            )

            chi_so_panel = chi_so[:n]

            diem = snp[
                f"{pp}_{cap}"
            ].to_numpy()[chi_so_panel]

            n_duong = int(
                (diem > 0).sum()
            )

            n_diem_0 = n - n_duong

            assert n_duong == (
                dong["So_SNP_diem_duong"]
            )

            assert n_diem_0 == (
                dong["So_SNP_diem_0"]
            )

            assert diem[0] == dong["Diem_max"]
            assert diem[-1] == dong["Diem_min"]

            # Đối chiếu báo cáo LD toàn genome
            ld = bang_ld.loc[(
                fold,
                cap,
                muc / 10,
                pp,
                cua_so,
                nguong,
                cl
            )]

            assert n == ld["So_SNP_giu"]

            assert n_ban_dau == (
                ld["So_SNP_ban_dau"]
            )

            ma = f"{dong_mang:02d}_{cl}"

            ma_bam = bam_tap_snp(
                chi_so_panel
            )

            cac_panel.append({
                "Fold": fold,
                "Cap": cap,
                "Ma_cau_hinh": ma,
                "Dong_mang": dong_mang,
                "Top_pct": muc / 10,
                "Phuong_phap": pp,
                "Cua_so_kb": cua_so,
                "Nguong_r2": nguong,
                "Chien_luoc": cl,
                "So_SNP_giu": n,
                "So_SNP_diem_0": n_diem_0,
                "SHA256_tap_SNP": ma_bam
            })

    assert len(cac_panel) == 54

    # Tìm panel đầy đủ trùng lặp
    dai_dien = {}

    for panel in cac_panel:

        ma_bam = panel["SHA256_tap_SNP"]

        ma = panel["Ma_cau_hinh"]

        if ma_bam not in dai_dien:

            dai_dien[ma_bam] = panel

        else:

            panel_goc = dai_dien[ma_bam]

            a = danh_sach_hang[
                panel["Dong_mang"]
            ][:panel["So_SNP_giu"]]

            b = danh_sach_hang[
                panel_goc["Dong_mang"]
            ][:panel_goc["So_SNP_giu"]]

            assert np.array_equal(
                np.sort(a),
                np.sort(b)
            )

        panel["Ma_panel_dai_dien"] = (
            dai_dien[ma_bam]["Ma_cau_hinh"]
        )

        panel["Trung_panel_day_du"] = (
            ma != panel["Ma_panel_dai_dien"]
        )

    # Tiền tố chung giữa 27 mảng thứ hạng
    tien_to = {}

    for a, b in combinations(
        range(27), 2
    ):

        tien_to[(a, b)] = do_dai_tien_to(
            danh_sach_hang[a],
            danh_sach_hang[b]
        )

    # So sánh 54 cấu hình panel
    so_cap_trung = 0
    so_cap_co_tien_to = 0

    for a, b in combinations(
        cac_panel, 2
    ):

        n_a = a["So_SNP_giu"]
        n_b = b["So_SNP_giu"]

        hang_a = a["Dong_mang"]
        hang_b = b["Dong_mang"]

        if hang_a == hang_b:

            l = min(n_a, n_b)

        else:

            khoa = tuple(
                sorted([hang_a, hang_b])
            )

            l = min(
                tien_to[khoa],
                n_a,
                n_b
            )

        assert 0 <= l <= min(n_a, n_b)

        trung_day_du = (
            a["SHA256_tap_SNP"]
            == b["SHA256_tap_SNP"]
        )

        so_cap_trung += int(
            trung_day_du
        )

        so_cap_co_tien_to += int(
            l > 0
        )

        ket_qua_cap.append({
            "Fold": fold,
            "Cap": cap,
            "Cau_hinh_A": a["Ma_cau_hinh"],
            "Cau_hinh_B": b["Ma_cau_hinh"],
            "So_SNP_A": n_a,
            "So_SNP_B": n_b,
            "Do_dai_tien_to_chung": l,
            "Trung_panel_day_du": trung_day_du
        })

    so_panel_khac_nhau = len(dai_dien)

    ket_qua_panel.extend(cac_panel)

    ket_qua_tong_hop.append({
        "Fold": fold,
        "Cap": cap,
        "So_SNP_ung_vien": so_snp,
        "So_mang_thu_hang": 27,
        "So_cau_hinh": 54,
        "So_panel_day_du_khac_nhau": (
            so_panel_khac_nhau
        ),
        "So_cau_hinh_trung_day_du": (
            54 - so_panel_khac_nhau
        ),
        "So_cap_trung_day_du": so_cap_trung,
        "So_cap_co_tien_to_chung": (
            so_cap_co_tien_to
        ),
        "So_cap_so_sanh": 1431
    })

    del mang_hang
    del mask_ld

    print(
        f"Fold {fold} {cap}: "
        f"{so_panel_khac_nhau}/54 "
        "panel đầy đủ khác nhau"
    )


def main():

    # Kiểm tra đủ 35 checkpoint
    for fold, cap in product(
        cac_fold, cac_cap
    ):

        file = (
            thu_muc_panel
            / f"fold{fold}/{cap}/checkpoint.json"
        )

        if not file.is_file():

            raise SystemExit(
                f"Thiếu checkpoint: {file}"
            )

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_checkpoint = thu_muc / "checkpoint.json"

    if file_checkpoint.exists():

        raise SystemExit(
            "Checkpoint tổng hợp đã tồn tại."
        )

    file_cp_ld = thu_muc_ld / "checkpoint.json"

    cp_ld = doc_json(file_cp_ld)

    assert cp_ld["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp_ld["So_to_hop"] == 770
    assert cp_ld["So_cau_hinh_panel"] == 1890
    assert cp_ld["Tong_luot_MAC_1_4"] == 0

    lay_hash(file_cp_ld)

    file_bang_ld = (
        thu_muc_ld
        / "cau_hinh_panel_theo_fold.csv"
    )

    kiem_tra_file(
        file_bang_ld,
        cp_ld["SHA256_dau_ra"]
    )

    bang_ld = pd.read_csv(
        file_bang_ld,
        dtype={"Cap": str}
    )

    assert len(bang_ld) == 1890

    bang_ld = bang_ld.set_index([
        "Fold",
        "Cap",
        "Top_pct",
        "Phuong_phap",
        "Cua_so_kb",
        "Nguong_r2",
        "Chien_luoc"
    ])

    assert bang_ld.index.is_unique

    for fold, cap in product(
        cac_fold, cac_cap
    ):

        kiem_tra_panel(
            fold,
            cap,
            bang_ld,
            cp_ld
        )

    df_panel = pd.DataFrame(
        ket_qua_panel
    )

    df_cap = pd.DataFrame(
        ket_qua_cap
    )

    df_tong_hop = pd.DataFrame(
        ket_qua_tong_hop
    )

    assert len(df_panel) == 1890
    assert len(df_cap) == 50085
    assert len(df_tong_hop) == 35

    assert (
        df_tong_hop["So_mang_thu_hang"].sum()
        == 945
    )

    assert (
        df_tong_hop["So_SNP_ung_vien"].sum()
        == cp_ld["Tong_luot_SNP_ung_vien"]
    )

    # Cùng cặp cấu hình trên cả 5 fold
    df_tien_to = df_cap.groupby(
        [
            "Cap",
            "Cau_hinh_A",
            "Cau_hinh_B"
        ],
        as_index=False
    ).agg(
        So_fold=("Fold", "size"),
        Tien_to_chung_min=(
            "Do_dai_tien_to_chung", "min"
        ),
        Tien_to_chung_max=(
            "Do_dai_tien_to_chung", "max"
        ),
        So_fold_trung_day_du=(
            "Trung_panel_day_du", "sum"
        )
    )

    assert len(df_tien_to) == 10017

    assert (
        df_tien_to["So_fold"] == 5
    ).all()

    luu_csv(
        df_panel,
        "kiem_tra_panel_day_du.csv"
    )

    luu_csv(
        df_cap,
        "so_sanh_cap_cau_hinh.csv"
    )

    luu_csv(
        df_tien_to,
        "tien_to_chung_5_fold.csv"
    )

    luu_csv(
        df_tong_hop,
        "tong_hop_trung_panel.csv"
    )

    so_panel_khac_nhau = int(
        df_tong_hop[
            "So_panel_day_du_khac_nhau"
        ].sum()
    )

    so_trung = int(
        df_panel["Trung_panel_day_du"].sum()
    )

    assert (
        so_panel_khac_nhau + so_trung
        == len(df_panel)
    )

    ghi_json(
        file_checkpoint,
        {
            "Trang_thai": "DA_KIEM_CHUNG",
            "So_fold": 5,
            "So_cap": 7,
            "So_to_hop": 35,
            "So_mang_thu_hang": 945,
            "So_cau_hinh_panel": len(df_panel),
            "So_cap_so_sanh": len(df_cap),
            "So_cap_tong_hop_5_fold": len(df_tien_to),
            "Tong_luot_SNP_ung_vien": int(
                df_tong_hop[
                    "So_SNP_ung_vien"
                ].sum()
            ),
            "So_panel_day_du_khac_nhau": (
                so_panel_khac_nhau
            ),
            "So_cau_hinh_trung_day_du": so_trung,
            "So_cau_hinh_co_diem_0": int(
                (df_panel["So_SNP_diem_0"] > 0).sum()
            ),
            "Kiem_tra_mask_LD": True,
            "Kiem_tra_tien_to_chung": True,
            "Loai_cau_hinh": False,
            "Co_dinh_kich_thuoc_panel": False,
            "SHA256_nguon": hash_nguon,
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve()
            ]),
            "SHA256_dau_ra": bam_cac_file(
                cac_file_dau_ra
            )
        }
    )

    print("\nSố tổ hợp:", len(df_tong_hop))

    print("Số mảng thứ hạng:", 945)

    print("Số cấu hình:", len(df_panel))

    print("Số cặp so sánh:", len(df_cap))

    print(
        "Panel đầy đủ khác nhau:",
        so_panel_khac_nhau
    )

    print(
        "Cấu hình trùng panel đầy đủ:",
        so_trung
    )

    print(
        "Cấu hình có SNP điểm 0:",
        int(
            (df_panel["So_SNP_diem_0"] > 0).sum()
        )
    )


if __name__ == "__main__":
    main()
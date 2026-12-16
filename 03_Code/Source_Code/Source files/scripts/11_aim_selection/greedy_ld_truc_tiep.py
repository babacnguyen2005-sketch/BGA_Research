"""
Greedy LD pruning tính r2 trực tiếp theo nhu cầu.

1. Chuẩn hóa genotype:

    Z_i = (X_i - Mean(X_i))
          / sqrt(sum((X_i - Mean(X_i))**2))

2. Unphased r2:

    r2_ij = (sum(Z_i * Z_j))**2

3. Điều kiện loại SNP j:

    abs(POS_i - POS_j) <= cua_so_kb * 1000

    r2_ij >= nguong_r2

Trong đó:
    X_i: Vector genotype của SNP i.
    Z_i: Vector genotype đã chuẩn hóa.
    POS_i: Vị trí SNP i trên NST.
    r2_ij: Bình phương tương quan genotype.
    i: SNP được giữ.
    j: SNP đang được kiểm tra.

Sắp xếp theo điểm ancestry giảm dần.
Nếu đồng điểm, sắp xếp theo VariantID.

Kiểm chứng trên chr22 Fold 1:
    3 cửa sổ * 3 ngưỡng * 3 phương pháp
    = 27 cấu hình.

So sánh chính xác tập SNP với Graph-based Greedy.
Không sử dụng Validation và Test.
Chưa áp dụng pruning chính thức toàn genome.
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
    goc, genome, plink,
    doc_json, ghi_json,
    tinh_sha256, bam_cac_file
)


def chuan_hoa_genotype(genotype):
    x = genotype.astype(
        np.float64,
        copy=True
    )

    x -= x.mean(
        axis=1,
        keepdims=True
    )

    chuan = np.sqrt(
        np.einsum("ij,ij->i", x, x)
    )

    da_hinh = chuan > 0

    np.divide(
        x,
        chuan[:, None],
        out=x,
        where=da_hinh[:, None]
    )

    return x, da_hinh


def greedy_truc_tiep(
    x, vi_tri, thu_tu,
    cua_so_kb, nguong
):
    so_snp = len(vi_tri)

    khoang_cach = cua_so_kb * 1000

    trai = np.searchsorted(
        vi_tri,
        vi_tri - khoang_cach,
        side="left"
    )

    phai = np.searchsorted(
        vi_tri,
        vi_tri + khoang_cach,
        side="right"
    )

    bi_chan = np.zeros(
        so_snp, dtype=bool
    )

    giu = np.zeros(
        so_snp, dtype=bool
    )

    so_lan_tinh_r2 = 0

    for i in thu_tu:

        if bi_chan[i]:
            continue

        giu[i] = True
        bi_chan[i] = True

        ung_vien = np.flatnonzero(
            ~bi_chan[trai[i]:phai[i]]
        ) + trai[i]

        if len(ung_vien) == 0:
            continue

        # Chia nhỏ để giới hạn RAM
        for a in range(0, len(ung_vien), 1024):

            j = ung_vien[a:a + 1024]

            genotype_j = x[j]

            r = np.einsum(
                "ij,ij->i",
                genotype_j,
                np.broadcast_to(
                    x[i],
                    genotype_j.shape
                )
            )

            r2 = np.clip(
                r ** 2, 0, 1
            )

            bi_chan[j[r2 >= nguong]] = True

            so_lan_tinh_r2 += len(j)

    assert bi_chan.all()

    return giu, so_lan_tinh_r2


def greedy_do_thi(do_thi, thu_tu):
    so_snp = do_thi.shape[0]

    bi_chan = np.zeros(
        so_snp, dtype=bool
    )

    giu = np.zeros(
        so_snp, dtype=bool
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

    return giu


def main():
    nst = 22
    fold = 1

    aim = goc / "data/processed/aim_selection"

    thu_muc_ld = aim / "ld/chr22_fold1_v2"

    thu_muc = thu_muc_ld / "greedy_truc_tiep"

    thu_muc.mkdir(
        parents=True,
        exist_ok=True
    )

    file_cp = thu_muc_ld / "checkpoint_ld.json"

    file_cp_chien_luoc = (
        thu_muc_ld / "chien_luoc_ld_checkpoint.json"
    )

    cp = doc_json(file_cp)
    cp_chien_luoc = doc_json(file_cp_chien_luoc)

    assert cp["Trang_thai"] == "DA_KIEM_CHUNG"
    assert cp["NST"] == nst
    assert cp["Fold"] == fold
    assert cp["Kiem_tra_toan_bo_cap"] is True

    assert cp_chien_luoc["So_cau_hinh"] == 27
    assert cp_chien_luoc["Top_rieng_la_tap_con"] is True

    hash_nguon = {}

    for bao_cao in [cp, cp_chien_luoc]:

        for nhom in [
            "SHA256_nguon",
            "SHA256_script",
            "SHA256_dau_ra"
        ]:

            for ten, ma_bam in bao_cao[nhom].items():

                if ten not in hash_nguon:
                    hash_nguon[ten] = tinh_sha256(
                        goc / ten
                    )

                assert hash_nguon[ten] == ma_bam, ten

    file_ung_vien = (
        thu_muc_ld / "ung_vien_top1.csv"
    )

    file_ld = (
        thu_muc_ld / "ld_gop_da_kiem_chung.csv"
    )

    file_chien_luoc = (
        thu_muc_ld / "so_sanh_chien_luoc_ld.csv"
    )

    file_extract = thu_muc_ld / "union_top1.txt"
    file_keep = thu_muc_ld / "Gop.keep"

    pfile = genome / f"chr{nst}_train_gon"

    for file in [
        file_ung_vien,
        file_ld,
        file_chien_luoc,
        file_extract,
        file_keep,
        plink,
        pfile.with_suffix(".pgen"),
        pfile.with_suffix(".pvar"),
        pfile.with_suffix(".psam")
    ]:
        assert file.relative_to(goc).as_posix() in (
            hash_nguon
        )

    ung_vien = pd.read_csv(
        file_ung_vien,
        float_precision="round_trip"
    )

    ld = pd.read_csv(
        file_ld,
        float_precision="round_trip"
    )

    ket_qua_cu = pd.read_csv(
        file_chien_luoc
    )

    ids = ung_vien["VariantID"].to_numpy()

    vi_tri = ung_vien["POS"].to_numpy()

    so_snp = len(ids)

    assert so_snp == cp["Union"]
    assert ung_vien["VariantID"].is_unique
    assert (np.diff(vi_tri) > 0).all()

    assert file_extract.read_text(
        encoding="utf-8"
    ).splitlines() == ids.tolist()

    # Đọc danh sách Training
    mau = pd.read_csv(
        file_keep,
        sep=r"\s+",
        dtype=str
    )

    mau = mau.rename(
        columns={"#FID": "FID"}
    )

    assert mau["IID"].is_unique

    assert (
        mau["FID"] == mau["IID"]
    ).all()

    assert len(mau) == cp["So_ca_the"]

    # Đọc REF allele từ PVAR
    tap_id = set(ids)

    ref = {}

    with pfile.with_suffix(".pvar").open(
        encoding="utf-8"
    ) as f:

        for dong in f:

            if dong.startswith("#"):
                continue

            chrom, pos, vid, r, alt = dong.split()[:5]

            if vid in tap_id:

                assert int(chrom) == nst
                assert vid not in ref

                ref[vid] = r

    assert set(ref) == tap_id

    # Xuất genotype một lần
    with TemporaryDirectory(
        prefix="tam_genotype_",
        dir=thu_muc
    ) as tam:

        prefix = Path(tam) / "genotype_union"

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

        assert raw["IID"].is_unique
        assert len(raw) == len(mau)

        assert set(raw["IID"]) == set(mau["IID"])

        cot_genotype = [
            f"{vid}_{ref[vid]}"
            for vid in ids
        ]

        assert set(raw.columns[6:]) == (
            set(cot_genotype)
        )

        genotype = raw[cot_genotype].to_numpy(
            dtype=np.float64
        ).T.copy()

        assert genotype.shape == (
            so_snp, len(mau)
        )

        assert np.isin(
            genotype, [0, 1, 2]
        ).all()

        file_log = thu_muc / "genotype_union.log"

        shutil.copy2(
            prefix.with_suffix(".log"),
            file_log
        )

        del raw

    x, da_hinh = chuan_hoa_genotype(
        genotype
    )

    del genotype

    assert da_hinh.all()

    # Đồ thị LD đã kiểm chứng ở pilot trước
    chi_so = {
        vid: i for i, vid in enumerate(ids)
    }

    assert ld["ID_A"].isin(ids).all()
    assert ld["ID_B"].isin(ids).all()

    cap_a = ld["ID_A"].map(
        chi_so
    ).to_numpy(dtype=np.int64)

    cap_b = ld["ID_B"].map(
        chi_so
    ).to_numpy(dtype=np.int64)

    assert (cap_a != cap_b).all()

    khoang_cach = np.abs(
        vi_tri[cap_a] - vi_tri[cap_b]
    )

    r2 = ld["R2_numpy"].to_numpy()

    assert np.isfinite(r2).all()
    assert ((r2 >= 0) & (r2 <= 1)).all()

    phuong_phap = [
        "GST_5", "In_5", "MI_5"
    ]

    ket_qua = []

    danh_sach_giu = pd.DataFrame({
        "VariantID": ids
    })

    for cua_so in cp["Cua_so_kb"]:

        # Tổng số cặp nếu tính toàn bộ cửa sổ
        phai = np.searchsorted(
            vi_tri,
            vi_tri + cua_so * 1000,
            side="right"
        )

        so_cap_day_du = int(
            (
                phai
                - np.arange(so_snp)
                - 1
            ).sum()
        )

        for nguong in cp["Nguong_r2"]:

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

            for pp in phuong_phap:

                diem = ung_vien[pp].to_numpy()

                thu_tu = np.lexsort(
                    (ids, -diem)
                )

                giu_cu = greedy_do_thi(
                    do_thi, thu_tu
                )

                giu_moi, so_lan_tinh = greedy_truc_tiep(
                    x,
                    vi_tri,
                    thu_tu,
                    cua_so,
                    nguong
                )

                so_giu = int(giu_moi.sum())

                sai_khac = int(
                    (giu_cu != giu_moi).sum()
                )

                assert sai_khac == 0, (
                    cua_so, nguong,
                    pp, sai_khac
                )

                assert not (
                    giu_moi[a] & giu_moi[b]
                ).any()

                top = ung_vien[
                    f"Top_{pp}"
                ].to_numpy(dtype=bool)

                so_giu_top = int(
                    (giu_moi & top).sum()
                )

                dong_cu = ket_qua_cu.loc[
                    (ket_qua_cu["Cua_so_kb"] == cua_so)
                    & (ket_qua_cu["Nguong_r2"] == nguong)
                    & (ket_qua_cu["Phuong_phap"] == pp)
                ]

                assert len(dong_cu) == 1

                dong_cu = dong_cu.iloc[0]

                assert so_giu == dong_cu["Giu_union"]
                assert so_giu_top == dong_cu["Giu_top_rieng"]

                assert so_lan_tinh <= so_cap_day_du

                ket_qua.append({
                    "Cua_so_kb": cua_so,
                    "Nguong_r2": nguong,
                    "Phuong_phap": pp,
                    "So_SNP_giu": so_giu,
                    "So_SNP_giu_top": so_giu_top,
                    "So_SNP_sai_khac": sai_khac,
                    "So_cap_day_du": so_cap_day_du,
                    "So_cap_tinh_truc_tiep": so_lan_tinh,
                    "Giam_so_cap_pct": (
                        100 * (
                            1 - so_lan_tinh / so_cap_day_du
                        )
                    )
                })

                ten = f"{pp}_{cua_so}kb_r2_{nguong}"

                danh_sach_giu[ten] = giu_moi

    df = pd.DataFrame(ket_qua)

    assert len(df) == 27
    assert (df["So_SNP_sai_khac"] == 0).all()

    file_ket_qua = thu_muc / "so_sanh_greedy.csv"

    file_snp_giu = thu_muc / "danh_sach_snp_giu.csv"

    df.to_csv(
        file_ket_qua,
        index=False
    )

    danh_sach_giu.to_csv(
        file_snp_giu,
        index=False
    )

    hash_nguon.update(
        bam_cac_file([
            file_cp,
            file_cp_chien_luoc
        ])
    )

    ghi_json(
        thu_muc / "checkpoint.json",
        {
            "NST": nst,
            "Fold": fold,
            "So_SNP_union": so_snp,
            "So_cau_hinh": len(df),
            "So_cau_hinh_khop_hoan_toan": int(
                (df["So_SNP_sai_khac"] == 0).sum()
            ),
            "Kiem_tra_tung_VariantID": True,
            "Ap_dung_bo_loc_chinh_thuc": False,
            "Lenh_PLINK": lenh,
            "SHA256_nguon": hash_nguon,
            "SHA256_script": bam_cac_file([
                Path(__file__).resolve()
            ]),
            "SHA256_dau_ra": bam_cac_file([
                file_log,
                file_ket_qua,
                file_snp_giu
            ])
        }
    )

    print("Số cấu hình:", len(df))

    print(
        df[[
            "Cua_so_kb",
            "Nguong_r2",
            "Phuong_phap",
            "So_SNP_giu",
            "So_SNP_sai_khac",
            "So_cap_day_du",
            "So_cap_tinh_truc_tiep",
            "Giam_so_cap_pct"
        ]].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
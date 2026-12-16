"""
Thống kê SNP thực sự được Decision Tree sử dụng.

1. Số SNP trung bình:

    N_mean = sum(N_i) / 5

    N_i: Số SNP được sử dụng tại fold i.

2. Jaccard:

    J(A, B) = |A giao B| / |A hop B|

    A, B: Tập SNP được cây sử dụng tại hai fold.

3. Jaccard trung bình:

    J_mean = sum(J_ij) / 10

    Có 10 cặp khác nhau giữa 5 fold.

Chỉ phân tích kết quả Decision Tree đã lưu.
Không dùng giao SNP giữa các fold để lọc feature.
Không huấn luyện lại, không sử dụng Test.
"""

from itertools import combinations, product

import pandas as pd

from pipeline_ml import (
    goc, cac_cap,
    cac_panel_ref, cac_panel_aim
)

from kiem_tra_maf_mac import (
    doc_json, tinh_sha256
)

ml = goc / "data/processed/ml_benchmark"

thu_muc = ml / "tong_hop/DT"

cp_tong_hop = doc_json(
    thu_muc / "checkpoint.json"
)

assert cp_tong_hop["Trang_thai"] == "DA_KIEM_CHUNG"

ket_qua = []

for cap, panel in product(
    cac_cap,
    cac_panel_ref + cac_panel_aim
):

    cac_tap = []

    so_snp = []

    do_sau = []

    ty_le = []

    for fold in range(1, 6):

        folder = ml / "DT" / f"fold{fold}/{cap}/{panel}"

        cp = doc_json(folder / "checkpoint.json")

        file = folder / "snp_duoc_su_dung.csv"

        ten = file.relative_to(goc).as_posix()

        assert tinh_sha256(file) == (
            cp["SHA256_dau_ra"][ten]
        )

        snp = pd.read_csv(file)

        tap = set(snp["SNP"])

        assert len(tap) == len(snp)
        assert len(tap) == cp["So_SNP_su_dung"]

        cac_tap.append(tap)

        so_snp.append(len(tap))

        do_sau.append(cp["Do_sau_cay"])

        ty_le.append(cp["Ty_le_SNP_su_dung_pct"])

    jaccard = []

    for A, B in combinations(cac_tap, 2):

        hop = A | B

        jaccard.append(
            len(A & B) / len(hop)
            if hop else 1.0
        )

    ket_qua.append({
        "Cap": cap,
        "Panel": panel,
        "SNP_mean": sum(so_snp) / 5,
        "SNP_min": min(so_snp),
        "SNP_max": max(so_snp),
        "Ty_le_SNP_mean_pct": sum(ty_le) / 5,
        "Do_sau_mean": sum(do_sau) / 5,
        "SNP_giao_5_fold": len(
            set.intersection(*cac_tap)
        ),
        "SNP_hop_5_fold": len(
            set.union(*cac_tap)
        ),
        "Jaccard_mean": sum(jaccard) / 10
    })

df = pd.DataFrame(ket_qua)

assert len(df) == 42

df.to_csv(
    thu_muc / "thong_ke_snp_dt.csv",
    index=False
)

print(
    df[df["Panel"].isin(cac_panel_aim)]
    .round(4).to_string(index=False)
)
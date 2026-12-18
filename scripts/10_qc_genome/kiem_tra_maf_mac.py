from pathlib import Path
from collections import Counter
from fractions import Fraction
import subprocess
import hashlib
import json
import csv
import sys

goc = Path(__file__).resolve().parents[2]
genome = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"
qc_genome = goc / "data/processed/qc_genome"
dau_ra = qc_genome / "maf_mac"
plink = goc / "tools/plink2/plink2.exe"

nguong_mac = [1, 2, 5, 10, 20, 50]
nguong_maf = [0.1, 0.5, 1, 2, 5, 10]


def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def doc_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def ghi_json(file, du_lieu):
    tam = file.with_name(file.name + ".tmp")
    tam.write_text(
        json.dumps(du_lieu, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    tam.replace(file)


def ghi_csv(file, tieu_de, cac_dong):
    tam = file.with_name(file.name + ".tmp")

    with tam.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(tieu_de)
        writer.writerows(cac_dong)

    tam.replace(file)


def bam_cac_file(cac_file):
    return {
        p.relative_to(goc).as_posix(): tinh_sha256(p)
        for p in cac_file
    }


def chuan_bi(fold):
    dau_ra.mkdir(parents=True, exist_ok=True)

    khoa = doc_json(
        splits / "khoa_thiet_ke_thuc_nghiem.json"
    )

    assert 1 <= fold <= khoa["So_CV_fold"]

    qc = khoa["QC_cau_truc"]

    assert qc["Trang_thai"] == "DA_CO_DINH"
    assert qc["Nhom_loai"] == ["C"]

    file_loai = qc_genome / "cau_truc/snp_loai_cau_truc.txt"
    file_cv = splits / "cv_folds.csv"

    assert tinh_sha256(file_loai) == qc["SHA256_file"][
        file_loai.relative_to(goc).as_posix()
    ]

    assert tinh_sha256(file_cv) == khoa["SHA256_file_dau_vao"][
        file_cv.relative_to(goc).as_posix()
    ]

    with file_cv.open(encoding="utf-8-sig", newline="") as f:
        cv = list(csv.DictReader(f))

    assert len(cv) == len({r["SampleID"] for r in cv})
    assert len(cv) == khoa["Train"]["So_ca_the"]

    train = {
        r["SampleID"] for r in cv
        if int(r["CV_Fold"]) != fold
    }

    validation = {
        r["SampleID"] for r in cv
        if int(r["CV_Fold"]) == fold
    }

    assert not train & validation
    assert len(train) + len(validation) == len(cv)
    assert train and validation

    # Danh sách mẫu sử dụng cho PLINK
    file_keep = dau_ra / f"fold{fold}_train.keep"

    noi_dung_keep = (
        "#FID\tIID\n"
        + "".join(f"{mau}\t{mau}\n" for mau in sorted(train))
    ).encode("utf-8")

    if file_keep.exists():
        assert file_keep.read_bytes() == noi_dung_keep
    else:
        file_keep.write_bytes(noi_dung_keep)

    hash_chung = bam_cac_file([
        file_cv,
        file_keep,
        file_loai,
        plink,
        Path(__file__).resolve()
    ])

    return {
        "Fold": fold,
        "So_ca_the": len(train),
        "So_allele": 2 * len(train),
        "File_keep": file_keep,
        "File_loai": file_loai,
        "QC": qc,
        "SHA256_chung": hash_chung
    }


def doc_phan_bo(file, so_allele):
    dem = Counter()

    with file.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            mac = int(r["MAC"])
            n = int(r["So_SNP"])

            assert 0 <= mac <= so_allele // 2
            assert n > 0
            assert mac not in dem

            assert abs(
                float(r["MAF"]) - mac / so_allele
            ) < 1e-12

            dem[mac] = n

    return dem


def xu_ly_nst(nst, cau_hinh):
    assert 1 <= nst <= 22

    fold = cau_hinh["Fold"]
    so_mau = cau_hinh["So_ca_the"]
    so_allele = cau_hinh["So_allele"]
    qc = cau_hinh["QC"]

    prefix = genome / f"chr{nst}_train_gon"
    out = dau_ra / f"chr{nst}_fold{fold}"

    file_acount = out.with_suffix(".acount")
    file_phan_bo = dau_ra / f"{out.name}_phan_bo.csv"
    file_checkpoint = dau_ra / f"{out.name}_checkpoint.json"

    file_kiem_ke = (
        qc_genome / f"cau_truc/chr{nst}_kiem_ke.json"
    )

    assert tinh_sha256(file_kiem_ke) == qc["SHA256_bao_cao_NST"][
        file_kiem_ke.relative_to(goc).as_posix()
    ]

    kiem_ke = doc_json(file_kiem_ke)

    so_snp_du_kien = (
        kiem_ke["Tong_SNP_PVAR"]
        - kiem_ke["So_SNP_theo_nhan"]["C"]
    )

    file_genome_checkpoint = (
        genome / f"bao_cao/chr{nst}.json"
    )

    genome_checkpoint = doc_json(file_genome_checkpoint)

    cac_file = [
        prefix.with_suffix(duoi)
        for duoi in [".pgen", ".pvar", ".psam"]
    ]

    hash_dau_vao = dict(cau_hinh["SHA256_chung"])

    for file in cac_file:
        ma_bam = tinh_sha256(file)

        assert ma_bam == genome_checkpoint["SHA256"][file.name]

        hash_dau_vao[file.relative_to(goc).as_posix()] = ma_bam

    hash_dau_vao.update(
        bam_cac_file([file_kiem_ke, file_genome_checkpoint])
    )

    # Bỏ qua NST nếu checkpoint và kết quả còn nguyên vẹn
    if file_checkpoint.exists():
        d = doc_json(file_checkpoint)

        assert d["NST"] == nst
        assert d["Fold"] == fold
        assert d["So_ca_the"] == so_mau
        assert d["So_allele"] == so_allele
        assert d["So_SNP"] == so_snp_du_kien
        assert d["SHA256_dau_vao"] == hash_dau_vao

        assert d["SHA256_dau_ra"] == bam_cac_file([
            file_acount, file_phan_bo
        ])

        dem = doc_phan_bo(file_phan_bo, so_allele)

        assert sum(dem.values()) == so_snp_du_kien

        return dem, d

    lenh = [
        str(plink),
        "--pfile", str(prefix),
        "--keep", str(cau_hinh["File_keep"]),
        "--exclude", str(cau_hinh["File_loai"]),
        "--freq", "counts",
        "cols=chrom,ref,alt,alt1freq,nobs",
        "--nonfounders",
        "--threads", "4",
        "--memory", "2048",
        "--out", str(out)
    ]

    subprocess.run(lenh, check=True)

    dem = Counter()
    ref_co_dinh = 0
    alt_co_dinh = 0

    # Tính MAC từ allele count
    with file_acount.open(encoding="utf-8") as f:
        cot = f.readline().lstrip("#").split()

        for dong in f:
            gia_tri = dong.split()

            assert len(gia_tri) == len(cot)

            r = dict(zip(cot, gia_tri))

            assert r["CHROM"] == str(nst)
            assert r["REF"] in {"A", "C", "G", "T"}
            assert r["ALT"] in {"A", "C", "G", "T"}
            assert r["REF"] != r["ALT"]

            alt = float(r["ALT1_CT"])
            tong = int(r["OBS_CT"])

            assert alt.is_integer()
            alt = int(alt)

            assert tong == so_allele
            assert 0 <= alt <= tong

            ref = tong - alt
            mac = min(ref, alt)

            dem[mac] += 1
            ref_co_dinh += int(alt == 0)
            alt_co_dinh += int(ref == 0)

    so_snp = sum(dem.values())

    assert so_snp == so_snp_du_kien
    assert dem[0] == ref_co_dinh + alt_co_dinh

    ghi_csv(
        file_phan_bo,
        ["MAC", "MAF", "So_SNP"],
        (
            [mac, mac / so_allele, n]
            for mac, n in sorted(dem.items())
        )
    )

    # Kiểm tra file vừa ghi
    assert doc_phan_bo(file_phan_bo, so_allele) == dem

    checkpoint = {
        "NST": nst,
        "Fold": fold,
        "So_ca_the": so_mau,
        "So_allele": so_allele,
        "So_SNP": so_snp,
        "REF_co_dinh": ref_co_dinh,
        "ALT_co_dinh": alt_co_dinh,
        "SHA256_dau_vao": hash_dau_vao,
        "SHA256_dau_ra": bam_cac_file([
            file_acount, file_phan_bo
        ])
    }

    ghi_json(file_checkpoint, checkpoint)

    return dem, checkpoint


def in_thong_ke(dem, so_allele):
    tong_snp = sum(dem.values())

    print("\nSố cá thể:", so_allele // 2)
    print("Số allele mỗi SNP:", so_allele)
    print("Tổng SNP:", tong_snp)
    print("Monomorphic:", dem[0])
    print("Singleton:", dem[1])
    print("Doubleton:", dem[2])
    print("Polymorphic:", tong_snp - dem[0])

    print("\nMAC tối thiểu\tSNP giữ\tSNP loại\tTỷ lệ giữ (%)")

    for nguong in nguong_mac:
        giu = sum(n for mac, n in dem.items() if mac >= nguong)

        print(
            nguong, giu, tong_snp - giu,
            round(100 * giu / tong_snp, 4),
            sep="\t"
        )

    print("\nMAF tối thiểu (%)\tSNP giữ\tSNP loại\tTỷ lệ giữ (%)")

    for nguong in nguong_maf:
        maf_min = Fraction(str(nguong)) / 100

        giu = sum(
            n for mac, n in dem.items()
            if Fraction(mac, so_allele) >= maf_min
        )

        print(
            nguong, giu, tong_snp - giu,
            round(100 * giu / tong_snp, 4),
            sep="\t"
        )


if __name__ == "__main__":
    nst = int(sys.argv[1]) if len(sys.argv) > 1 else 22
    fold = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    cau_hinh = chuan_bi(fold)
    dem, checkpoint = xu_ly_nst(nst, cau_hinh)

    print("REF cố định:", checkpoint["REF_co_dinh"])
    print("ALT cố định:", checkpoint["ALT_co_dinh"])

    in_thong_ke(dem, cau_hinh["So_allele"])

from pathlib import Path
import subprocess
import csv
import gzip
import json
import shutil
import argparse

# ==========================================
# 1. Khai báo đường dẫn và cấu hình
# ==========================================

def tim_thu_muc_goc():

    for thu_muc in Path(__file__).resolve().parents:

        if all(
            (thu_muc / ten).is_dir()
            for ten in [
                "data", "configs", "scripts", "metadata"
            ]
        ):
            return thu_muc

    raise FileNotFoundError(
        "Khong tim thay thu muc goc du an."
    )

thu_muc_goc = tim_thu_muc_goc()

thu_muc_raw = thu_muc_goc / "data/raw"
thu_muc_king = thu_muc_goc / "data/processed/king"

bcftools = Path(r"C:\msys64\ucrt64\bin\bcftools.exe")
plink2 = thu_muc_goc / "tools/plink2/plink2.exe"

thu_muc_king.mkdir(parents=True, exist_ok=True)

cau_hinh = [
    "--threads", "8",
    "--memory", "4096"
]

tham_so = argparse.ArgumentParser()

tham_so.add_argument(
    "--nst", type=int, choices=range(1, 23),
    nargs="+", default=list(range(1, 23))
)

tham_so.add_argument("--don-dep", action="store_true")

lua_chon = tham_so.parse_args()


# ==========================================
# 2. Các hàm hỗ trợ
# ==========================================

def chay_lenh(lenh):

    lenh_moi = []

    for x in lenh:
        lenh_moi.append(str(x))

    lenh = lenh_moi

    print("\nĐang chạy:", subprocess.list2cmdline(lenh),
          flush=True)

    subprocess.run(lenh, check=True)


def dem_dong(duong_dan):

    dem = 0

    with duong_dan.open(encoding="utf-8") as file:

        for dong in file:

            if dong.strip() and not dong.startswith("#"):
                dem += 1

    return dem


def doc_id_snp(duong_dan):

    with duong_dan.open(encoding="utf-8") as file:

        return [
            dong.strip()
            for dong in file
            if dong.strip()
        ]


def doc_id_pvar(duong_dan):

    with duong_dan.open(encoding="utf-8") as file:

        return [
            dong.split()[2]
            for dong in file
            if dong.strip() and not dong.startswith("#")
        ]


def doc_id_psam(duong_dan):

    with duong_dan.open(encoding="utf-8") as file:

        cot = file.readline().lstrip("#").split()

        vi_tri_iid = cot.index("IID")

        return [
            dong.split()[vi_tri_iid]
            for dong in file
            if dong.strip()
        ]


def tim_vcf(nst):

    return thu_muc_raw / (
        f"1kGP_high_coverage_Illumina.chr{nst}"
        ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
    )


# ==========================================
# 3. Xác định danh sách mẫu chuẩn
# ==========================================

with gzip.open(tim_vcf(22), "rt") as file:

    for dong in file:

        if dong.startswith("#CHROM"):

            mau_chuan = dong.rstrip().split("\t")[9:]
            break

    else:
        raise ValueError("Không tìm thấy VCF header.")

if len(mau_chuan) != 3202 or len(set(mau_chuan)) != 3202:
    raise ValueError("Danh sách mẫu VCF không hợp lệ.")

file_metadata = thu_muc_goc / (
    "data/processed/metadata_3202_pedigree_groups.csv"
)

with file_metadata.open(encoding="utf-8-sig") as file:

    mau_metadata = [
        dong["SampleID"]
        for dong in csv.DictReader(file)
    ]

if len(mau_metadata) != 3202 or set(mau_metadata) != set(mau_chuan):
    raise ValueError("Sample ID không khớp metadata.")


# ==========================================
# 4. Xử lý một nhiễm sắc thể
# ==========================================

def xu_ly_nst(nst):

    print(f"\n{'=' * 50}")
    print(f"ĐANG XỬ LÝ NHIỄM SẮC THỂ {nst}")
    print("=" * 50, flush=True)

    vcf_goc = tim_vcf(nst)

    toan_bo = thu_muc_king / f"chr{nst}_toan_bo"
    sau_qc = thu_muc_king / f"chr{nst}_sau_qc"
    loc_ld = thu_muc_king / f"chr{nst}_loc_ld"
    sau_ld = thu_muc_king / f"chr{nst}_sau_loc_ld"

    vcf_loc = Path(str(toan_bo) + ".vcf.gz")

    file_hoan_thanh = thu_muc_king / f"chr{nst}_hoan_thanh.json"

    # Kiểm tra checkpoint nếu đã hoàn thành trước đó
    if file_hoan_thanh.exists():

        thong_ke_cu = json.loads(
            file_hoan_thanh.read_text(encoding="utf-8")
        )

        so_snp_ban_dau = thong_ke_cu["SNP_ban_dau"]

        print("Đã có checkpoint. Kiểm tra lại đầu ra.")

    # Tận dụng kết quả chr22 đã thực hiện thủ công
    elif nst == 22 and sau_ld.with_suffix(".pgen").exists():

        print("Tận dụng kết quả chr22 đã có.")

        so_snp_ban_dau = dem_dong(
            toan_bo.with_suffix(".pvar")
        )

    else:

        dung_luong_trong = (
            shutil.disk_usage(thu_muc_king).free / 1024**3
        )

        print(f"Dung lượng còn trống: {dung_luong_trong:.2f} GiB")

        if dung_luong_trong < 10:
            raise RuntimeError("Ổ đĩa còn dưới 10 GiB.")

        # Bước 1: Trích xuất SNP toàn bộ NST
        chay_lenh([
            bcftools, "view",
            "-m2", "-M2", "-v", "snps",
            "--threads", "8",
            "-Oz", "-o", vcf_loc,
            vcf_goc
        ])

        # Bước 2: Chuyển đổi sang PGEN
        chay_lenh([
            plink2,
            "--vcf", vcf_loc,
            "--double-id",
            "--snps-only", "just-acgt",
            "--set-all-var-ids", "@:#:$r:$a",
            *cau_hinh,
            "--make-pgen",
            "--out", toan_bo
        ])

        so_snp_ban_dau = dem_dong(
            toan_bo.with_suffix(".pvar")
        )

        # Bước 3: Quality Control
        chay_lenh([
            plink2,
            "--pfile", toan_bo,
            "--rm-dup", "exclude-all", "list",
            "--maf", "0.05",
            "--geno", "0.02",
            *cau_hinh,
            "--make-pgen",
            "--out", sau_qc
        ])

        # Bước 4: LD pruning
        chay_lenh([
            plink2,
            "--pfile", sau_qc,
            "--indep-pairwise", "500kb", "0.2",
            *cau_hinh,
            "--out", loc_ld
        ])

        # Bước 5: Tạo bộ genotype cuối cùng
        chay_lenh([
            plink2,
            "--pfile", sau_qc,
            "--extract", loc_ld.with_suffix(".prune.in"),
            *cau_hinh,
            "--make-pgen",
            "--out", sau_ld
        ])

    # ======================================
    # 5. Kiểm chứng kết quả
    # ======================================

    for duoi in [".pgen", ".pvar", ".psam"]:

        file_cuoi = sau_ld.with_suffix(duoi)

        if not file_cuoi.is_file() or file_cuoi.stat().st_size == 0:
            raise RuntimeError(f"File không hợp lệ: {file_cuoi}")

    snp_giu = doc_id_snp(
        loc_ld.with_suffix(".prune.in")
    )

    snp_loai = doc_id_snp(
        loc_ld.with_suffix(".prune.out")
    )

    snp_cuoi = doc_id_pvar(
        sau_ld.with_suffix(".pvar")
    )

    mau_cuoi = doc_id_psam(
        sau_ld.with_suffix(".psam")
    )

    tap_giu = set(snp_giu)
    tap_loai = set(snp_loai)

    so_snp_qc = len(snp_giu) + len(snp_loai)

    if len(tap_giu) != len(snp_giu):
        raise ValueError("Trùng ID trong danh sách SNP giữ.")

    if len(tap_loai) != len(snp_loai):
        raise ValueError("Trùng ID trong danh sách SNP loại.")

    if tap_giu & tap_loai:
        raise ValueError("Danh sách giữ và loại bị giao nhau.")

    if set(snp_cuoi) != tap_giu or len(snp_cuoi) != len(snp_giu):
        raise ValueError("PVAR cuối không khớp prune.in.")

    if sau_qc.with_suffix(".pvar").exists():

        id_qc = doc_id_pvar(sau_qc.with_suffix(".pvar"))

        if len(id_qc) != so_snp_qc or set(id_qc) != tap_giu | tap_loai:
            raise ValueError("SNP sau QC không khớp kết quả LD.")

    if mau_cuoi != mau_chuan:
        raise ValueError("Sample ID hoặc thứ tự mẫu không khớp.")

    if not 0 < len(snp_cuoi) <= so_snp_qc <= so_snp_ban_dau:
        raise ValueError("Số lượng SNP không hợp lệ.")

    # ======================================
    # 6. Lưu thống kê và checkpoint
    # ======================================

    thong_ke = {
        "NST": nst,
        "So_mau": len(mau_cuoi),
        "SNP_ban_dau": so_snp_ban_dau,
        "SNP_sau_QC": so_snp_qc,
        "SNP_loai_LD": len(snp_loai),
        "SNP_sau_LD": len(snp_cuoi)
    }

    if file_hoan_thanh.exists() and thong_ke != thong_ke_cu:
        raise ValueError("Kết quả không khớp checkpoint.")

    file_tam = file_hoan_thanh.with_suffix(".tmp")

    file_tam.write_text(
        json.dumps(thong_ke, indent=4),
        encoding="utf-8"
    )

    file_tam.replace(file_hoan_thanh)

    print("\n=== KẾT QUẢ ===")

    for ten, gia_tri in thong_ke.items():
        print(f"{ten}: {gia_tri}")

    # ======================================
    # 7. Dọn dữ liệu trung gian nếu được yêu cầu
    # ======================================

    if lua_chon.don_dep:

        danh_sach_xoa = [vcf_loc]

        for tien_to in [toan_bo, sau_qc]:

            for duoi in [".pgen", ".pvar", ".psam"]:

                danh_sach_xoa.append(
                    tien_to.with_suffix(duoi)
                )

        for file in danh_sach_xoa:

            if file.exists():

                file.unlink()

                print("Đã dọn file trung gian:", file.name)

    return thong_ke


# ==========================================
# 8. Lưu bảng thống kê tổng hợp
# ==========================================

def luu_bang_thong_ke():

    danh_sach = []

    for nst in range(1, 23):

        file = thu_muc_king / f"chr{nst}_hoan_thanh.json"

        if file.exists():

            danh_sach.append(
                json.loads(file.read_text(encoding="utf-8"))
            )

    if not danh_sach:
        return

    file_csv = thu_muc_king / "thong_ke_snp_king.csv"

    with file_csv.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(danh_sach[0])
        )

        writer.writeheader()
        writer.writerows(danh_sach)

    print(f"\nĐã hoàn thành: {len(danh_sach)}/22 NST")

    print(
        "Tổng SNP sau LD:",
        sum(x["SNP_sau_LD"] for x in danh_sach)
    )


# ==========================================
# 9. Chạy chương trình chính
# ==========================================

for nst in sorted(set(lua_chon.nst)):

    xu_ly_nst(nst)

    luu_bang_thong_ke()

print("\nHOÀN THÀNH CÁC NST ĐƯỢC YÊU CẦU.")

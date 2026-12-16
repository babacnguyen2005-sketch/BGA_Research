from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import shutil

goc = Path(__file__).resolve().parents[2]
thu_muc = goc / "data/processed/qc_genome/cau_truc"
genome = goc / "data/processed/genome_train"
splits = goc / "data/processed/splits"

file_khoa = splits / "khoa_thiet_ke_thuc_nghiem.json"
file_quy_tac = thu_muc / "quy_tac_loc_cau_truc_v2.json"
file_tong_hop = thu_muc / "tong_hop_cau_truc_genome.json"
file_manifest = goc / "data/processed/panels/manifest_ket_hop170_chinh_thuc.csv"

def tinh_sha256(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def doc_json(file):
    return json.loads(file.read_text(encoding="utf-8"))

khoa = doc_json(file_khoa)
tong_hop = doc_json(file_tong_hop)
quy_tac = doc_json(file_quy_tac)

assert khoa["Trang_thai"] == "DA_CO_DINH"
assert "QC_cau_truc" not in khoa
assert tong_hop["So_NST"] == 22
assert quy_tac["Nguong_loai_pct"] == 2.0
assert tong_hop["Quyet_dinh"] == "Can_xem_xet"

hash_quy_tac = tinh_sha256(file_quy_tac)
hash_manifest = tinh_sha256(file_manifest)

assert hash_quy_tac == tong_hop["SHA256_quy_tac"]
assert hash_manifest == tong_hop["SHA256_manifest"]

# Kiểm chứng dữ liệu và thiết kế thực nghiệm
for ten, ma_bam in khoa["SHA256_file_dau_vao"].items():
    assert tinh_sha256(goc / ten) == ma_bam, ten

dem = Counter()
panel_anh_huong = {}
hash_nguon = {}

file_loai = thu_muc / "snp_loai_cau_truc.txt"
file_chi_tiet = thu_muc / "snp_loai_cau_truc.tsv"

tam_loai = file_loai.with_suffix(".txt.tmp")
tam_chi_tiet = file_chi_tiet.with_suffix(".tsv.tmp")

with tam_loai.open("w", encoding="utf-8") as f_id, \
        tam_chi_tiet.open("w", encoding="utf-8", newline="") as f_ct:

    writer = None

    for nst in range(1, 23):
        file_bao_cao = thu_muc / f"chr{nst}_kiem_ke.json"
        d = doc_json(file_bao_cao)

        assert d["NST"] == nst
        assert d["SHA256"]["Quy_tac"] == hash_quy_tac
        assert d["SHA256"]["Manifest_panel"] == hash_manifest

        for cot in [
            "Duplicate_SNP",
            "Duplicate_PVAR",
            "Duplicate_record_VCF",
            "Trung_khoa_chua_phan_biet"
        ]:
            assert d[cot] == 0

        vcf = goc / (
            f"data/raw/1kGP_high_coverage_Illumina.chr{nst}"
            ".filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
        )
        pvar = genome / f"chr{nst}_train_gon.pvar"

        assert tinh_sha256(vcf) == d["SHA256"]["VCF"]
        assert tinh_sha256(pvar) == d["SHA256"]["PVAR"]

        for ten in [
            f"chr{nst}_de_xuat_loai.tsv",
            f"chr{nst}_panel.tsv",
            f"chr{nst}_chi_tiet_trung_khoa.tsv"
        ]:
            assert tinh_sha256(thu_muc / ten) == d["SHA256"][ten]

        hash_nguon[file_bao_cao.relative_to(goc).as_posix()] = (
            tinh_sha256(file_bao_cao)
        )

        dem_nst = Counter()
        da_gap = set()

        # Chỉ đưa nhóm C vào danh sách loại
        with (thu_muc / f"chr{nst}_de_xuat_loai.tsv").open(
            encoding="utf-8", newline=""
        ) as f:

            reader = csv.DictReader(f, delimiter="\t")

            if writer is None:
                writer = csv.DictWriter(
                    f_ct,
                    fieldnames=reader.fieldnames,
                    delimiter="\t"
                )
                writer.writeheader()

            for r in reader:
                vid = r["VariantID"]
                nhan = r["Nhan"]

                assert vid.startswith(f"{nst}:")
                assert vid not in da_gap
                assert nhan in {"B1", "B2", "C"}

                da_gap.add(vid)
                dem_nst[nhan] += 1

                if nhan == "C":
                    f_id.write(vid + "\n")
                    writer.writerow(r)

        for nhan in ["B1", "B2", "C"]:
            assert dem_nst[nhan] == d["So_SNP_theo_nhan"][nhan]

        dem.update(d["So_SNP_theo_nhan"])

        # Thống kê riêng panel tham chiếu
        with (thu_muc / f"chr{nst}_panel.tsv").open(
            encoding="utf-8", newline=""
        ) as f:

            for r in csv.DictReader(f, delimiter="\t"):
                if r["Nhan"] == "C":
                    assert r["rsid"] not in panel_anh_huong
                    panel_anh_huong[r["rsid"]] = r

assert dict(dem) == tong_hop["So_SNP_theo_nhan"]

assert dem["A"] == 59884984
assert dem["B1"] == 464460
assert dem["B2"] == 0
assert dem["C"] == 1249706

tong_snp = sum(dem.values())
so_loai = dem["C"]
so_giu = dem["A"] + dem["B1"]

assert tong_snp == 61599150
assert so_giu == 60349444
assert tong_snp == so_loai + so_giu

# Xác nhận chính xác hai marker Seldin
panel_du_kien = {
    "rs10954737": "7:83903731:T:C",
    "rs1503767": "12:118451683:T:G"
}

assert set(panel_anh_huong) == set(panel_du_kien)

for rsid, vid in panel_du_kien.items():
    r = panel_anh_huong[rsid]
    assert r["VariantID"] == vid
    assert r["Seldin128"] == "1"
    assert r["Kidd55"] == "0"
    assert r["Gabara5"] == "0"

# Công nhận danh sách sau khi kiểm chứng
tam_loai.replace(file_loai)
tam_chi_tiet.replace(file_chi_tiet)

cac_file = [
    file_loai,
    file_chi_tiet,
    file_quy_tac,
    file_tong_hop,
    file_manifest,
    Path(__file__).resolve()
]

hash_file = {
    file.relative_to(goc).as_posix(): tinh_sha256(file)
    for file in cac_file
}

khoa["QC_cau_truc"] = {
    "Trang_thai": "DA_CO_DINH",
    "Phuong_an": 2,
    "Nhom_giu": ["A", "B1"],
    "Nhom_loai": ["C"],
    "Nhom_khong_phat_sinh": ["B2"],
    "Nguong_ban_dau_pct": 2.0,
    "Quyet_dinh": "Xem_xet_thu_cong_sau_kiem_ke",
    "Ly_do": (
        "Giu SNP B1 vi chua co bang chung can loai toan bo. "
        "Loai nhom C de tranh nhieu SNP record tai cung locus."
    ),
    "So_SNP_ban_dau": tong_snp,
    "So_SNP_loai": so_loai,
    "So_SNP_giu": so_giu,
    "Ty_le_loai_pct": 100 * so_loai / tong_snp,
    "Pham_vi": ["Train", "CV", "Test"],
    "Nhanh_nghien_cuu": "Xay_dung_panel_BGA",
    "Ap_dung_cho_benchmark_panel": False,
    "Panel_anh_huong": panel_anh_huong,
    "SHA256_file": hash_file,
    "SHA256_bao_cao_NST": hash_nguon
}

# Lưu phiên bản khóa thiết kế trước QC
file_sao_luu = splits / "khoa_thiet_ke_truoc_qc_cau_truc.json"

if file_sao_luu.exists():
    assert tinh_sha256(file_sao_luu) == tinh_sha256(file_khoa)
else:
    shutil.copy2(file_khoa, file_sao_luu)

file_tam = file_khoa.with_suffix(".tmp")
file_tam.write_text(
    json.dumps(khoa, indent=4, ensure_ascii=False),
    encoding="utf-8"
)
file_tam.replace(file_khoa)

print("Số SNP ban đầu:", tong_snp)
print("Số SNP loại:", so_loai)
print("Số SNP giữ:", so_giu)
print("Tỷ lệ loại:", round(100 * so_loai / tong_snp, 4), "%")

for rsid, r in panel_anh_huong.items():
    print(rsid, r["VariantID"], r["Nhan"])

print("SHA256 danh sách loại:", tinh_sha256(file_loai))
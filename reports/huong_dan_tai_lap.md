# Hướng dẫn tái lập

Chạy từ thư mục gốc bga-analysis. Cần Python 3.12, numpy, pandas, scikit-learn, xgboost, matplotlib, threadpoolctl và toàn bộ data/raw, data/processed cùng metadata. Hồ sơ Git chỉ gồm dữ liệu tổng hợp và mã.

## Công cụ dòng lệnh

- Cần **bcftools** và htslib để kiểm tra index và trích xuất genotype từ 22 VCF nén có chỉ mục. Môi trường hiện tại dùng bcftools 1.23.1/htslib 1.23.1. Script đánh giá cuối đọc biến môi trường BCFTOOLS, mặc định là C:/msys64/ucrt64/bin/bcftools.exe trên Windows.
- Các bước chuẩn bị genome và KING ở giai đoạn đầu cần **PLINK 2**. Các script hiện hành dùng tools/plink2/plink2.exe. Kiểm tra phiên bản và khả năng thực thi trước khi chạy.
- Một số script đầu pipeline lưu đường dẫn bcftools Windows cố định. Nếu cài ở vị trí khác hoặc dùng Linux/macOS, cập nhật đường dẫn tương ứng trong script; biến BCFTOOLS bên dưới áp dụng cho script đánh giá cuối.
- Cài các gói Python theo requirements.txt trong git_BGA. Cần có các VCF, chỉ mục tương ứng và metadata đầy đủ trong bga-analysis.

Kiểm tra trên PowerShell (đổi đường dẫn nếu cài khác):

    $env:BCFTOOLS = "C:/msys64/ucrt64/bin/bcftools.exe"
    & $env:BCFTOOLS --version
    & ./tools/plink2/plink2.exe --version

Ví dụ Linux/macOS cho script đánh giá cuối, sau khi chuẩn bị đầu vào:

    export BCFTOOLS="$(command -v bcftools)"
    "$BCFTOOLS" --version

## Kiểm chứng trước khi chạy

    python -B -m unittest discover -s tests -v
    python -B scripts/nghien_cuu_cuoi/kiem_chung_ket_qua.py

## Tái lập ở thư mục riêng

    python -B scripts/nghien_cuu_cuoi/toi_uu_panel.py --out data/processed/chay_lai
    python -B scripts/nghien_cuu_cuoi/phan_loai_phan_cap.py --out data/processed/chay_lai
    python -B scripts/nghien_cuu_cuoi/giai_thich_mo_hinh.py --out data/processed/chay_lai

Hai lệnh dưới đây chỉ dùng để tái lập kết quả lịch sử trên tập Test đã tái sử dụng.

    python -B scripts/nghien_cuu_cuoi/danh_gia_cuoi_cung.py --out data/processed/chay_lai
    python -B scripts/nghien_cuu_cuoi/tong_hop_nghien_cuu.py --out data/processed/chay_lai

Kiểm chứng bổ sung trên Development CV và bootstrap dự đoán đã lưu:

    python -B scripts/nghien_cuu_cuoi/kiem_chung_bo_sung.py --repo . --out data/processed/chay_lai_bo_sung

Mã gốc của script được bảo trì lưu tại data/archive/phien_ban_ma_nguon. SHA-256 trước/sau nằm trong bien_ban_bao_tri.json. Thời gian chạy có thể khác nhau. Các tệp đầu vào lớn chỉ có trong bản nghiên cứu đầy đủ.

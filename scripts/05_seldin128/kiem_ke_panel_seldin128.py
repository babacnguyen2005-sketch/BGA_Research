"""
Mục đích: Kiểm kê các file Excel Seldin-128 trong thư mục metadata.
Các file cần kiểm tra:
"""
from pathlib import Path
import xlrd

# 1. Xác định thư mục gốc dự án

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
        "Không tìm thấy thư mục gốc dự án."
    )


thu_muc_goc = tim_thu_muc_goc()

thu_muc_metadata = thu_muc_goc / "metadata"

# 2. Danh sách file nguồn Seldin

danh_sach_file = [
    "2041-2223-2-1-S2.XLS",
    "2041-2223-2-1-S3.XLS",
    "2041-2223-2-1-S6.XLS",
    "2041-2223-2-1-S7.XLS"
]

# 3. Kiểm tra từng file Excel

for ten_file in danh_sach_file:

    duong_dan = thu_muc_metadata / ten_file

    assert duong_dan.is_file(), f"Thiếu file: {ten_file}"

    print("\n" + "=" * 60)

    print("TÊN FILE:", ten_file)

    print("Dung lượng (byte):", duong_dan.stat().st_size)

    workbook = xlrd.open_workbook(str(duong_dan))

    print("Số Sheet:", workbook.nsheets)

    print("Tên các Sheet:", workbook.sheet_names())

    # 4. Kiểm tra từng Sheet

    for sheet in workbook.sheets():

        print("\n--- SHEET:", sheet.name, "---")

        print("Số hàng:", sheet.nrows)

        print("Số cột:", sheet.ncols)

        so_hang = min(10, sheet.nrows)

        so_cot = min(15, sheet.ncols)

        print("\nCác hàng và cột đầu tiên:")

        for i in range(so_hang):

            gia_tri = sheet.row_values(
                i,
                start_colx=0,
                end_colx=so_cot
            )

            print(f"Hàng {i + 1}:", gia_tri)

    workbook.release_resources()

print("\nHOÀN THÀNH KIỂM KÊ FILE SELDIN-128.")
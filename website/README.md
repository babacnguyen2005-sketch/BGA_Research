# BGA Atlas

Web Demo dự đoán quần thể tham chiếu từ dữ liệu genotype SNP/VCF theo GRCh38 bằng Categorical Naive Bayes.

## Chạy bản tĩnh

Tải kho về và mở `website/index.html` trong trình duyệt, hoặc chạy lệnh sau từ thư mục gốc kho:

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory website
```

Mở http://127.0.0.1:8765/ và chọn **Thử dữ liệu mẫu**. Bản tĩnh chứa hệ số và thống kê Train tổng hợp của 6.722 SNP; các kiểu gen người dùng được xử lý trong trình duyệt. Mẫu thử mô phỏng cho EAS → KHV. Có thể thử panel nhỏ hoặc tùy chọn, tùy số SNP khớp.

## Chế độ tra SNP ngoài danh sách

Cần Python 3.12, NumPy, bcftools, 22 VCF gốc GRCh38 có chỉ mục và bộ chia Train đã khóa trong thư mục bga-analysis đầy đủ. Từ gốc kho:

```sh
python -m pip install -r requirements.txt
python -B scripts/nghien_cuu_cuoi/website_bga.py --repo /duong/dan/bga-analysis --site website --port 8765
```

Thay đường dẫn bga-analysis theo máy đang dùng. Mở địa chỉ localhost do chương trình in ra. Máy chủ chỉ nhận tọa độ truy vấn để tính số lượng kiểu gen trên 2.561 mẫu Train; mã mẫu và kiểu gen người dùng ở trong trình duyệt.

## Kiểm thử

Với Node.js 22 trở lên, từ gốc kho:

```sh
node --test tests/website.test.cjs
```

Mô hình dự đoán lớp tham chiếu gần nhất. Độ chính xác của panel tùy chọn cần được đánh giá riêng.

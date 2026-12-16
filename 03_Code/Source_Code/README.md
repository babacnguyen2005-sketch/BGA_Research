# BGA Research – Xây dựng và tối ưu hóa panel AIM-SNP

## 1. Giới thiệu

Nghiên cứu xây dựng và đánh giá các panel Ancestry Informative Marker SNP (AIM-SNP) phục vụ phân loại nguồn gốc tổ tiên địa lý (Biogeographical Ancestry – BGA) bằng các phương pháp Machine Learning.

Nghiên cứu sử dụng dữ liệu giải trình tự toàn genome của 1000 Genomes Project, kết hợp phân tích cấu trúc gia đình, kiểm soát chất lượng genotype, lựa chọn AIM-SNP, Linkage Disequilibrium pruning và đánh giá mô hình phân loại.

Mục tiêu là xây dựng một hướng tối ưu hóa thống nhất cho bảy cấp phân loại, cân bằng giữa hiệu năng dự đoán, kích thước panel SNP, độ ổn định và chi phí tính toán.

## 2. Dữ liệu nghiên cứu

| Đặc điểm                         |              Giá trị |
| -------------------------------- | -------------------: |
| Nguồn dữ liệu                    | 1000 Genomes Project |
| Genome build                     |               GRCh38 |
| Nhiễm sắc thể thường             |                   22 |
| Tổng số cá thể                   |                3.202 |
| Population                       |                   26 |
| Superpopulation                  |                    5 |
| Nhóm gia đình theo Pedigree      |                1.869 |
| Nhóm gia đình sau đối chiếu KING |                1.849 |
| Cá thể Training                  |                2.561 |
| Cá thể Test                      |                  641 |
| Nhóm gia đình Training           |                1.480 |
| Nhóm gia đình Test               |                  369 |
| Cross-validation                 |               5 fold |

Năm superpopulation gồm AFR, AMR, EAS, EUR và SAS.

Dữ liệu nguồn được cung cấp bởi International Genome Sample Resource (IGSR):

https://www.internationalgenome.org/

## 3. Thiết kế thực nghiệm

Sử dụng Group-aware Stratified Split để phân chia Training và Test theo nhóm gia đình, hạn chế rò rỉ thông tin do quan hệ huyết thống giữa các tập dữ liệu.

Cross-validation gồm năm fold trên tập Training. Các bước xử lý phụ thuộc vào mẫu, tính điểm AIM, lựa chọn SNP và huấn luyện mô hình được thực hiện dựa trên tập training tương ứng của từng fold.

Tập Test được giữ riêng để đánh giá cuối cùng sau khi hoàn thành quá trình tối ưu hóa.

### Bảy cấp phân loại

| Cấp | Nội dung                          |
| --- | --------------------------------- |
| 5   | Phân loại 5 superpopulation       |
| 26  | Phân loại trực tiếp 26 population |
| AFR | Phân loại population trong AFR    |
| AMR | Phân loại population trong AMR    |
| EAS | Phân loại population trong EAS    |
| EUR | Phân loại population trong EUR    |
| SAS | Phân loại population trong SAS    |

## 4. Panel SNP tham chiếu

| Panel                       | Số SNP |
| --------------------------- | -----: |
| Gabara5                     |      5 |
| Kidd55                      |     55 |
| Seldin128                   |    128 |
| Tập hợp SNP không trùng lặp |    170 |

Các panel tham chiếu được chuẩn hóa về GRCh38, đối chiếu vị trí, allele và Variant ID trước khi trích xuất genotype.

Tập hợp 170 SNP phục vụ chuẩn hóa và trích xuất dữ liệu chung cho ba panel tham chiếu.

## 5. Quality Control

| Giai đoạn                             |       Số SNP |
| ------------------------------------- | -----------: |
| Genome Training ban đầu               |   61.599.150 |
| SNP bị loại theo QC cấu trúc          |    1.249.706 |
| SNP sau QC cấu trúc                   |   60.349.444 |
| SNP đạt MAC ≥ 5 trung bình qua 5 fold | 27.743.027,4 |

Các nội dung kiểm soát chất lượng gồm:

- Kiểm tra cấu trúc locus và Variant ID.
- Kiểm tra Missingness.
- Khảo sát Minor Allele Frequency và Minor Allele Count.
- Khảo sát ảnh hưởng của cấu trúc gia đình.
- Khảo sát phân bố allele theo population.
- Đánh giá độ ổn định SNP giữa các fold.

Ngưỡng MAC ≥ 5 được áp dụng trên tập training tương ứng của từng fold trong quá trình xây dựng panel AIM-SNP.

## 6. AIM Selection

Ba phương pháp tính điểm AIM được khảo sát:

- GST: chỉ số phân hóa di truyền dựa trên heterozygosity.
- In: Informativeness for Assignment.
- MI: Mutual Information dựa trên genotype.

Các cấu hình lựa chọn SNP bao gồm:

- Top 0,1%, 0,5% và 1%.
- Cửa sổ LD và ngưỡng r² khác nhau.
- Chiến lược Union và Top riêng.
- Lựa chọn SNP theo từng cấp phân loại.

Quá trình khảo sát toàn genome tạo ra 1.890 cấu hình panel ứng viên trên năm fold.

Các cấu hình này chưa phải panel tối ưu cuối cùng.

## 7. Machine Learning Benchmark

Bốn mô hình được đánh giá:

- K-Nearest Neighbors (KNN).
- Categorical Naive Bayes (NB).
- Decision Tree (DT).
- Extreme Gradient Boosting (XGB).

Sáu panel được sử dụng trong benchmark gồm Gabara5, Kidd55, Seldin128, GST, In và MI.

### Cấu hình AIM baseline

| Tham số          | Giá trị                         |
| ---------------- | ------------------------------- |
| Top SNP          | 1%                              |
| Cửa sổ LD        | 500 kb                          |
| Ngưỡng r²        | 0,5                             |
| Chiến lược       | Union                           |
| Kích thước panel | Toàn bộ SNP còn lại sau pruning |

### Quy mô benchmark

| Nội dung                 | Số lượng |
| ------------------------ | -------: |
| Mô hình                  |        4 |
| Cấp phân loại            |        7 |
| Panel                    |        6 |
| Fold                     |        5 |
| Lượt huấn luyện          |      840 |
| Tổ hợp tổng hợp 5 fold   |      168 |
| Lượt dự đoán Out-of-fold |  184.392 |

### Chỉ số đánh giá

- Accuracy.
- Balanced Accuracy.
- Macro Precision.
- Macro Recall.
- Macro F1.
- Confusion Matrix.
- Thời gian huấn luyện và dự đoán.

Macro F1 trung bình qua năm fold được sử dụng làm chỉ số chính để so sánh hiệu năng.

Trong 252 phép so sánh giữa các panel AIM và panel tham chiếu, có 245 phép so sánh cho Macro F1 cao hơn, tương đương 97,22%.

Kết quả này chưa chứng minh ưu thế tại cùng kích thước panel hoặc ý nghĩa thống kê.

## 8. Quy trình nghiên cứu

| Phần | Nội dung                                    | Trạng thái     |
| ---- | ------------------------------------------- | -------------- |
| 1    | Thu thập và kiểm chứng dữ liệu              | Hoàn thành     |
| 2    | Phân nhóm gia đình bằng Pedigree và KING    | Hoàn thành     |
| 3    | Chuẩn hóa panel SNP tham chiếu              | Hoàn thành     |
| 4    | Thiết kế Training, Test và Cross-validation | Hoàn thành     |
| 5    | Chuẩn bị genotype toàn genome               | Hoàn thành     |
| 6    | Quality Control                             | Hoàn thành     |
| 7    | AIM Selection                               | Hoàn thành     |
| 8    | Machine Learning Benchmark                  | Hoàn thành     |
| 9    | Tối ưu hóa panel AIM-SNP mới                | Chưa thực hiện |
| 10   | Hierarchical Classification                 | Chưa thực hiện |
| 11   | Explainable AI – SHAP                       | Chưa thực hiện |
| 12   | Tổng hợp kết quả và báo cáo                 | Chưa thực hiện |

## 9. Cấu trúc mã nguồn

```text
Source_Code/
├── README.md
├── requirements.txt
├── Source files/
│   ├── scripts/
│   │   ├── 01_kiem_chung_du_lieu/
│   │   ├── 02_metadata_pedigree/
│   │   ├── 03_king/
│   │   ├── 04_kidd55/
│   │   ├── 05_seldin128/
│   │   ├── 06_gabara5/
│   │   ├── 07_ket_hop_panel/
│   │   ├── 08_thiet_ke_thuc_nghiem/
│   │   ├── 09_chuan_bi_genome/
│   │   ├── 10_qc_genome/
│   │   ├── 11_aim_selection/
│   │   └── 12_ml_benchmark/
│   └── data/
│       └── processed/
└── Results/
    ├── 01_Kiem_chung_du_lieu/
    ├── 02_Phan_nhom_gia_dinh/
    ├── 03_Panel_tham_chieu/
    ├── 04_Train_Test_CV/
    ├── 05_Genotype/
    ├── 06_Quality_Control/
    ├── 07_AIM_Selection/
    └── 08_ML_Benchmark/
```

Bộ mã nguồn hiện gồm 85 script Python, trong đó có 80 script nghiên cứu và 5 script tổng hợp kết quả.

Thư mục Source files giữ cấu trúc tương đối của dự án gốc. Thư mục Results chứa các bảng thống kê được tổ chức theo từng phần nghiên cứu.

## 10. Kết quả nghiên cứu

| Nhóm kết quả                       | Số bảng CSV |
| ---------------------------------- | ----------: |
| Kiểm chứng dữ liệu                 |           4 |
| Phân nhóm gia đình                 |           5 |
| Panel tham chiếu                   |           6 |
| Training, Test và Cross-validation |           6 |
| Genotype                           |           4 |
| Quality Control                    |          11 |
| AIM Selection                      |          26 |
| ML Benchmark                       |          19 |
| Tổng cộng                          |          81 |

Trong đó có 61 bảng kết quả chính và 20 bảng Pilot Study.

Các kết quả Pilot Study được lưu riêng, phản ánh khảo sát trên chr22, fold 1 và không được xem là kết quả đánh giá toàn genome.

## 11. Môi trường thực nghiệm

### Hệ thống

- Windows 64-bit.
- RAM khoảng 16 GiB.
- 32 luồng xử lý logic.
- PLINK sử dụng 4 luồng và giới hạn bộ nhớ 2.048 MiB.

### Môi trường Machine Learning

- Python 3.12.
- NumPy 2.4.4.
- Pandas 3.0.2.
- Scikit-learn 1.9.1.
- XGBoost 3.4.1.
- SciPy 1.18.1.
- Threadpoolctl 3.8.0.
- Requests 2.34.2.
- Xlrd 2.0.2.

Cài đặt các thư viện Python trong môi trường Windows:

```cmd
py -3.12 -m pip install -r requirements.txt
```

### Môi trường xử lý genome

MSYS2 UCRT64:

- Python 3.14.3.
- NumPy 2.4.1.
- Pandas 2.3.3.

### Công cụ Bioinformatics

- PLINK 2.0.0-b.1.4.
- BCFtools 1.23.1.
- Tabix.

Trang chính thức:

- PLINK: https://www.cog-genomics.org/plink/2.0/
- BCFtools: https://samtools.github.io/bcftools/
- MSYS2: https://www.msys2.org/

Các công cụ Bioinformatics được cài đặt riêng, không được quản lý bởi requirements.txt.

## 12. Hướng dẫn sử dụng mã nguồn

Các script được tổ chức theo trình tự thực hiện nghiên cứu, từ kiểm chứng dữ liệu đến Machine Learning Benchmark.

Các script Machine Learning được chạy bằng Python 3.12. Một số script xử lý genome sử dụng Python trong môi trường MSYS2 UCRT64.

Để chạy lại toàn bộ pipeline, cần chuẩn bị dữ liệu VCF, metadata, tài liệu panel tham chiếu, các công cụ Bioinformatics và dữ liệu trung gian tương ứng.

Một số đường dẫn và tham số hệ thống cần được điều chỉnh theo môi trường cài đặt.

Các script tổng hợp hồ sơ được thiết kế để chạy từ dự án nghiên cứu gốc.

## 13. Kiểm chứng và khả năng tái lập

Các giai đoạn nghiên cứu sử dụng checkpoint và SHA256 để kiểm tra tính toàn vẹn của dữ liệu đầu vào, mã nguồn và kết quả đầu ra.

Kết quả ML Benchmark đã được kiểm toán trên:

- 845 checkpoint.
- 4.719 file.
- 15 bảng thống kê được tính lại và đối chiếu.

Bộ mã nguồn này phục vụ kiểm tra phương pháp, cấu trúc pipeline và kết quả nghiên cứu đã tổng hợp.

Do giới hạn dung lượng và phạm vi công bố dữ liệu, repository không chứa toàn bộ VCF, genotype, dữ liệu trung gian, danh sách cá thể hoặc kết quả dự đoán chi tiết theo cá thể.

Vì vậy, repository chưa phải bộ dữ liệu độc lập có thể chạy lại toàn bộ pipeline ngay sau khi tải xuống.

## 14. Giới hạn nghiên cứu

- Cross-validation hiện tại là đánh giá trong quá trình phát triển phương pháp.
- Chưa thực hiện đánh giá cuối cùng trên tập Test.
- Chưa lựa chọn hướng tối ưu thống nhất cho bảy cấp phân loại.
- Các mô hình phân loại nội bộ superpopulation được đánh giá có điều kiện theo nhãn superpopulation thật.
- Kết quả hiện tại chưa phải kết quả Hierarchical Classification hoàn chỉnh.
- Các panel AIM và panel tham chiếu có kích thước khác nhau.
- Độ lệch chuẩn qua năm fold là thống kê mô tả, không phải khoảng tin cậy.
- Các nhãn population và superpopulation phản ánh hệ thống phân nhóm của bộ dữ liệu, không đồng nhất với quốc tịch, dân tộc hoặc bản sắc cá nhân.
- Khả năng khái quát hóa trên các quần thể độc lập cần được đánh giá bổ sung.

## 15. Trạng thái nghiên cứu

Đã hoàn thành Phần 1–8 trong tổng số 12 phần nghiên cứu.

Các kết quả hiện tại là cơ sở để tiếp tục tối ưu hóa panel AIM-SNP, xây dựng Hierarchical Classification, giải thích mô hình bằng SHAP và đánh giá cuối cùng trên tập Test.

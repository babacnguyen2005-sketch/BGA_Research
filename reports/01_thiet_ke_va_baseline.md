# Thiết kế tối ưu và baseline

Train gồm 2.561 cá thể, 1.480 nhóm gia đình. Test gồm 641 cá thể, 369 nhóm. Development CV có 5 fold và 7 cấp. GRCh38, 60.349.444 SNP sau QC cấu trúc, MAC tối thiểu 5, missingness 0, QC riêng theo fold. Không dùng genotype Test trong bước này.

## Baseline tốt nhất theo cấp

| Cap | Model | Panel | SNP_mean | Macro_F1_mean | Macro_F1_OOF |
| --- | --- | --- | --- | --- | --- |
| 26 | NB | GST | 47025.800000 | 0.678287 | 0.682490 |
| 5 | NB | GST | 50327.800000 | 0.987341 | 0.987373 |
| 5 | NB | In | 50266.200000 | 0.987341 | 0.987373 |
| 5 | NB | MI | 50261.400000 | 0.987341 | 0.987373 |
| AFR | XGB | MI | 103702.200000 | 0.653354 | 0.657515 |
| AMR | KNN | MI | 36587.400000 | 0.881451 | 0.884196 |
| EAS | NB | In | 65314.400000 | 0.820926 | 0.822224 |
| EUR | NB | GST | 67145.200000 | 0.701422 | 0.701788 |
| EUR | NB | In | 67184.000000 | 0.701422 | 0.701788 |
| SAS | NB | MI | 88316.600000 | 0.866065 | 0.867414 |

## Tổng hợp 7 cấp

| Model | Panel | Macro_F1_overall | Macro_F1_cap_thap_nhat | SNP_mean_7_cap |
| --- | --- | --- | --- | --- |
| NB | In | 0.785000 | 0.626765 | 65465.628571 |
| NB | GST | 0.783746 | 0.624178 | 65449.342857 |
| NB | MI | 0.780963 | 0.613942 | 65473.685714 |
| XGB | MI | 0.672683 | 0.529489 | 65473.685714 |
| XGB | GST | 0.665173 | 0.523063 | 65449.342857 |
| XGB | In | 0.663985 | 0.518179 | 65465.628571 |
| KNN | MI | 0.628917 | 0.339378 | 65473.685714 |
| KNN | In | 0.622225 | 0.325237 | 65465.628571 |
| KNN | GST | 0.621479 | 0.325312 | 65449.342857 |
| NB | Seldin128 | 0.493910 | 0.315436 | 128.000000 |
| NB | Kidd55 | 0.486885 | 0.297849 | 55.000000 |
| XGB | Kidd55 | 0.466165 | 0.265632 | 55.000000 |
| XGB | Seldin128 | 0.448181 | 0.282935 | 128.000000 |
| DT | In | 0.438604 | 0.274467 | 65465.628571 |
| DT | MI | 0.433536 | 0.273918 | 65473.685714 |
| DT | GST | 0.423388 | 0.269504 | 65449.342857 |
| DT | Kidd55 | 0.395900 | 0.219632 | 55.000000 |
| KNN | Kidd55 | 0.385358 | 0.169436 | 55.000000 |
| KNN | Seldin128 | 0.367892 | 0.204161 | 128.000000 |
| DT | Seldin128 | 0.337201 | 0.200027 | 128.000000 |
| NB | Gabara5 | 0.328252 | 0.112162 | 5.000000 |
| XGB | Gabara5 | 0.322635 | 0.128535 | 5.000000 |
| DT | Gabara5 | 0.318247 | 0.140469 | 5.000000 |
| KNN | Gabara5 | 0.231832 | 0.050044 | 5.000000 |

Macro F1 chung là trung bình đều của 7 cấp. Baseline sử dụng panel lớn hơn nhiều so với mục tiêu assay. Protocol gốc là thiết kế ban đầu. Xem protocol_thuc_hien.json.

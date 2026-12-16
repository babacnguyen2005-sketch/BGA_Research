from pathlib import Path
from collections import defaultdict
import pandas as pd

# 1. Xac dinh duong dan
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


ROOT = tim_thu_muc_goc()
OUT = ROOT / "data/processed"

# 2. Doc metadata da doi chieu
df = pd.read_csv(
    OUT / "metadata_comparison_3202.csv",
    dtype=str,
    keep_default_na=False
)

# 3. Kiem tra dieu kien dau vao
assert len(df) == 3202
assert df["SampleID"].is_unique
assert df["_merge"].eq("both").all()

sample_ids = set(df["SampleID"])

# 4. Khoi tao do thi
graph = defaultdict(set)

for sample in sample_ids:
    graph[sample] = set()


# 5. Ham tao lien ket hai chieu
def connect(a, b):

    if a != b:
        graph[a].add(b)
        graph[b].add(a)


# 6. Ket noi cac thanh vien cung FamilyID
for family, members in df.groupby("FamilyID"):

    if family in {"", "0", "NA", "Unknown"}:
        continue

    ids = members["SampleID"].tolist()

    for sample in ids[1:]:
        connect(ids[0], sample)


# 7. Ket noi quan he bo me - con
# Su dung ca hai nguon metadata

parent_columns = [
    "FatherID_ped",
    "MotherID_ped",
    "FatherID_pop",
    "MotherID_pop"
]

for _, row in df.iterrows():

    child = row["SampleID"]

    for col in parent_columns:

        parent = row[col]

        if parent not in {"", "0", "NA", "Unknown"}:
            connect(child, parent)


# 8. Tim cac thanh phan lien thong
visited = set()
group_map = {}

group_number = 0

for sample in sorted(sample_ids):

    if sample in visited:
        continue

    group_number += 1

    group_id = f"FG{group_number:04d}"

    stack = [sample]

    while stack:

        current = stack.pop()

        if current in visited:
            continue

        visited.add(current)

        # Chi gan nhom cho mau co trong VCF
        if current in sample_ids:
            group_map[current] = group_id

        for neighbor in graph[current]:

            if neighbor not in visited:
                stack.append(neighbor)


# 9. Gan FamilyGroup cho moi ca the
df["FamilyGroup"] = df["SampleID"].map(group_map)

assert df["FamilyGroup"].notna().all()

# 10. Kiem tra cac lien ket da duoc bao toan
for _, row in df.iterrows():

    child = row["SampleID"]

    for col in parent_columns:

        parent = row[col]

        if parent in sample_ids:

            assert group_map[child] == group_map[parent]


# 11. Tao metadata nghien cuu
metadata = df[[
    "SampleID",
    "Population",
    "Superpopulation",
    "Sex_ped",
    "FatherID_ped",
    "MotherID_ped",
    "FamilyID",
    "FamilyGroup"
]].copy()

metadata = metadata.rename(columns={
    "Sex_ped": "Sex",
    "FatherID_ped": "FatherID",
    "MotherID_ped": "MotherID"
})

# 12. Thong ke kich thuoc nhom
group_sizes = metadata.groupby("FamilyGroup").size()

print("=== FAMILY GROUP SUMMARY ===")

print("Total samples:", len(metadata))
print("Original Family IDs:", df["FamilyID"].nunique())
print("New Family Groups:", len(group_sizes))

print("Singleton groups:", (group_sizes == 1).sum())
print("Multi-member groups:", (group_sizes > 1).sum())
print("Largest group:", group_sizes.max())

print("\n=== GROUP SIZE DISTRIBUTION ===")
print(group_sizes.value_counts().sort_index())

print("\n=== TOP 10 LARGEST GROUPS ===")
print(group_sizes.sort_values(ascending=False).head(10))

print("\n=== GROUPS PER POPULATION ===")
print(metadata.groupby("Population")["FamilyGroup"].nunique())

print("\n=== GROUPS WITH MULTIPLE POPULATION LABELS ===")
print(
    (
        metadata.groupby("FamilyGroup")["Population"]
        .nunique() > 1
    ).sum()
)

print("\n=== METADATA PREVIEW ===")
print(metadata.head(10).to_string(index=False))

# 13. Luu ket qua
metadata.to_csv(
    OUT / "metadata_3202_pedigree_groups.csv",
    index=False
)

group_sizes.rename("GroupSize").to_csv(
    OUT / "family_group_sizes_3202.csv"
)

print("\n=== SAVED ===")
print(OUT / "metadata_3202_pedigree_groups.csv")
print(OUT / "family_group_sizes_3202.csv")
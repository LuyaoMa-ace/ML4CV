"""Print the layout of the PRW dataset mounted on Kaggle, to check paths and .mat keys."""
import os
from pathlib import Path

from scipy.io import loadmat

INPUT_ROOT = Path("/kaggle/input")

# 1. Where is the dataset, and what is in it?
for dirpath, dirnames, filenames in os.walk(INPUT_ROOT):
    depth = Path(dirpath).relative_to(INPUT_ROOT).parts
    if len(depth) > 3:
        dirnames.clear()
        continue
    print(f"{dirpath}  ({len(dirnames)} dirs, {len(filenames)} files)")
    for name in sorted(filenames)[:5]:
        print(f"    {name}")

# 2. Locate the root folder that contains 'frames'
roots = [p.parent for p in INPUT_ROOT.rglob("frames") if p.is_dir()]
assert roots, "no 'frames' folder found under /kaggle/input"
root = roots[0]
print("\nDATASET ROOT:", root)

# 3. Keys and shapes of the split files
for split_file in ["frame_train.mat", "frame_test.mat", "ID_train.mat", "ID_test.mat"]:
    path = next(root.rglob(split_file), None)
    if path is None:
        print(split_file, "-> NOT FOUND")
        continue
    mat = loadmat(path)
    keys = {k: getattr(v, "shape", None) for k, v in mat.items() if not k.startswith("__")}
    print(split_file, keys)

# 4. Keys and content of one annotation file
ann_dir = next(root.rglob("annotations"))
first = sorted(ann_dir.glob("*.mat"))[0]
mat = loadmat(first)
print("\nannotation example:", first.name)
for key, value in mat.items():
    if not key.startswith("__"):
        print(" ", key, getattr(value, "shape", None), "\n", value[:3])

# 5. query_info.txt and query_box
qinfo = next(root.rglob("query_info.txt"))
print("\nquery_info.txt first lines:")
print("".join(open(qinfo).readlines()[:3]))
print("n query images:", len(list(next(root.rglob("query_box")).glob("*.jpg"))))
print("n frames:", len(list((root / "frames").glob("*.jpg"))))

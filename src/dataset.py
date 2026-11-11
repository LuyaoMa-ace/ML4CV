"""PRW (Person Re-identification in the Wild) dataset for Person Search.

Layout checked on Kaggle:
- frames/<name>.jpg                  full scene images
- annotations/<name>.jpg.mat         `box_new`: (N, 5) rows [pid, x, y, w, h], pid == -2 means ambiguous
- frame_train.mat / frame_test.mat   keys `img_index_train` / `img_index_test`
- query_info.txt                     rows "pid x y w h frame_name" (frame name without extension)

Every item in `PRWDataset.annotations` has the fields that `eval_search_prw` reads:
`img_name`, `boxes` (N, 4) in [x1, y1, x2, y2], `pids` (N,), `cam_id`.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

KAGGLE_INPUT = Path("/kaggle/input")
AMBIGUOUS_PID = -2
ANNOTATION_KEYS = ("box_new", "anno_file", "anno_previous")


def find_prw_root(input_root=KAGGLE_INPUT):
    """Return the folder that contains `frames/`, wherever Kaggle mounted the dataset."""
    candidates = [p.parent for p in Path(input_root).rglob("frames") if p.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"no 'frames' folder under {input_root}")
    return candidates[0]


def _read_frame_names(mat_path, key):
    """Read a list of frame names from frame_train.mat / frame_test.mat (stored as nested arrays)."""
    names = []
    for entry in loadmat(mat_path)[key].ravel():
        while isinstance(entry, np.ndarray) and entry.size > 0:
            entry = entry.ravel()[0]
        name = str(entry)
        names.append(name if name.endswith(".jpg") else name + ".jpg")
    return names


def _camera_id(img_name):
    # "c1s1_000151.jpg" -> 1
    return int(img_name.split("s")[0][1:])


def _load_frame_annotation(root, img_name):
    mat = loadmat(root / "annotations" / f"{img_name}.mat")
    key = next((k for k in ANNOTATION_KEYS if k in mat), None)
    if key is None:
        raise KeyError(f"{img_name}: none of {ANNOTATION_KEYS} in {list(mat)}")
    rows = np.asarray(mat[key], dtype=np.float64).reshape(-1, 5)
    boxes = rows[:, 1:].copy()
    boxes[:, 2:] += boxes[:, :2]  # [x, y, w, h] -> [x1, y1, x2, y2]
    return {
        "img_name": img_name,
        "boxes": boxes.astype(np.float32),
        "pids": rows[:, 0].astype(np.int64),
        "cam_id": _camera_id(img_name),
    }


def _load_query_annotations(root):
    annotations = []
    for line in (root / "query_info.txt").read_text().splitlines():
        if not line.strip():
            continue
        pid, x, y, w, h, frame = line.split()
        img_name = frame + ".jpg"
        annotations.append({
            "img_name": img_name,
            "boxes": np.array([[float(x), float(y), float(x) + float(w), float(y) + float(h)]], dtype=np.float32),
            "pids": np.array([int(pid)], dtype=np.int64),
            "cam_id": _camera_id(img_name),
        })
    return annotations


class PRWDataset(Dataset):
    """One of: "train", "val", "test" (gallery) or "query".

    PRW ships no validation set, so "val" is a fixed random subset of `val_size` frames taken
    out of frame_train.mat (the other frames form "train").
    Queries are returned as the full scene frame plus the query box, so the model sees the same
    context in query and gallery.
    """

    def __init__(self, root, split, transform=None, val_size=570, seed=0):
        assert split in ("train", "val", "test", "query")
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.img_prefix = self.root / "frames"

        if split == "query":
            self.annotations = _load_query_annotations(self.root)
            return

        if split == "test":
            names = _read_frame_names(self.root / "frame_test.mat", "img_index_test")
        else:
            names = _read_frame_names(self.root / "frame_train.mat", "img_index_train")
            order = np.random.RandomState(seed).permutation(len(names))
            chosen = order[:val_size] if split == "val" else order[val_size:]
            names = [names[i] for i in sorted(chosen)]
        self.annotations = [_load_frame_annotation(self.root, n) for n in names]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        anno = self.annotations[index]
        image = Image.open(self.img_prefix / anno["img_name"]).convert("RGB")
        target = {
            "boxes": torch.from_numpy(anno["boxes"]).float(),
            "labels": torch.ones(len(anno["boxes"]), dtype=torch.int64),  # single class: person
            "pids": torch.from_numpy(anno["pids"]),
        }
        if self.transform is not None:
            image, target = self.transform(image, target)
        else:
            image = TF.to_tensor(image)
        return image, target


class RandomHorizontalFlip:
    """Flip image and boxes together, then convert the image to a tensor."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, target):
        image = TF.to_tensor(image)
        if torch.rand(1).item() < self.p:
            width = image.shape[-1]
            image = image.flip(-1)
            boxes = target["boxes"].clone()
            boxes[:, [0, 2]] = width - target["boxes"][:, [2, 0]]
            target = {**target, "boxes": boxes}
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))

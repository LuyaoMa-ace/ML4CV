"""Person-search mAP / top-1 on the validation frames, used to choose hyper-parameters without the test set.

    python -m src.val_search --root <PRW root> --ckpt runs/arc.pt --out runs/arc.val.json
Gallery: the validation frames held out from frame_train.mat. Queries: for every labelled identity, its first box
in each camera, kept only if another camera of the validation frames also shows that identity. Scoring is the same
`eval_search_prw` with the same setting as for the test set (ignore_cam_id=True).
These frames are never trained on, but their identities also occur in the training frames, and the gallery is much
smaller than the test one: the numbers rank configurations, they are not comparable with test results.
"""
import argparse
import json

import numpy as np
import torch

from .dataset import PRWDataset
from .eval_function import eval_search_prw
from .inference import extract_gallery, extract_queries, load_model


class ValQueries(PRWDataset):
    """One query (scene frame + one box) per identity and camera of the validation frames."""

    def __init__(self, gallery):
        self.root, self.img_prefix, self.split, self.transform = gallery.root, gallery.img_prefix, "query", None
        cameras, first = {}, {}
        for anno in gallery.annotations:
            for box, pid in zip(anno["boxes"], anno["pids"]):
                if pid < 0:
                    continue
                cameras.setdefault(int(pid), set()).add(anno["cam_id"])
                first.setdefault((int(pid), anno["cam_id"]), (anno["img_name"], box))
        self.annotations = [
            {"img_name": name, "boxes": box[None], "pids": np.array([pid], dtype=np.int64), "cam_id": cam}
            for (pid, cam), (name, box) in sorted(first.items()) if len(cameras[pid]) > 1
        ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--det_thresh", type=float, default=0.5)
    ap.add_argument("--val_size", type=int, default=570, help="must match the value used for training")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = PRWDataset(a.root, "train", val_size=a.val_size)
    pids = np.concatenate([x["pids"] for x in train.annotations])
    model, ck = load_model(a.ckpt, pids, device)

    gallery = PRWDataset(a.root, "val", val_size=a.val_size)
    queries = ValQueries(gallery)
    print("validation gallery", len(gallery), "queries", len(queries))
    dets, feats = extract_gallery(model, gallery, device)
    res = eval_search_prw(gallery, queries, dets, feats, extract_queries(model, queries, device),
                          a.det_thresh, ignore_cam_id=True)
    out = {"ckpt": a.ckpt, "split": "val", "ignore_cam_id": True, "det_thresh": a.det_thresh, "epoch": ck["epoch"], "args": ck["args"],
           "frames": len(gallery), "queries": len(queries),
           "mAP": float(res["mAP"]), "top1": float(res["accs"][0])}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"val mAP {out['mAP']:.4f} top1 {out['top1']:.4f}")


if __name__ == "__main__":
    main()

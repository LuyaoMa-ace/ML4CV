"""Score a trained checkpoint on the PRW test set at several detection thresholds and dump a JSON.

    python -m src.evaluate --root <PRW root> --ckpt weights/baseline_ep12.pt --out runs/baseline.eval.json
The gallery / query features are extracted once; only the scoring is repeated per threshold.
"""
import argparse
import json

import numpy as np
import torch

from .dataset import PRWDataset
from .eval_function import eval_search_prw
from .inference import evaluate, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9])
    ap.add_argument("--top10_out", default=None, help="also dump the top-10 gallery hits of every query (for figures)")
    ap.add_argument("--val_size", type=int, default=570, help="must match the value used for training")
    ap.add_argument("--cross_camera", dest="ignore_cam_id", action="store_false",
                    help="extra, harder analysis: drop gallery images of the query's camera. The default keeps them "
                         "(ignore_cam_id=True), as required by the course FAQ and used in the literature")
    ap.add_argument("--min_size", type=int, default=None, help="override the input resolution used in training")
    ap.add_argument("--max_size", type=int, default=None)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = PRWDataset(a.root, "train", val_size=a.val_size)
    pids = np.concatenate([x["pids"] for x in train.annotations])
    model, ck = load_model(a.ckpt, pids, device, a.min_size, a.max_size)
    print("checkpoint epoch", ck["epoch"], "| backbone", ck["args"].get("backbone", "resnet50"),
          "| loss", ck["args"].get("reid_loss", "oim"))

    results = {}
    first = a.thresholds[0]
    res, cache = evaluate(model, a.root, device, det_thresh=first, ignore_cam_id=a.ignore_cam_id)
    results[first] = {"mAP": float(res["mAP"]), "top1": float(res["accs"][0])}
    if a.top10_out:  # ranked hits at the first threshold; small enough to ship with the repo
        top10 = [{"query_img": r["query_img"], "query_roi": r["query_roi"], "gallery": r["gallery"]} for r in res["results"]]
        json.dump({"det_thresh": first, "results": top10}, open(a.top10_out, "w"))
    gallery, query = PRWDataset(a.root, "test"), PRWDataset(a.root, "query")
    dets, feats = cache["gallery"]
    for t in a.thresholds[1:]:
        print("det_thresh", t)
        res = eval_search_prw(gallery, query, dets, feats, cache["query"], t, a.ignore_cam_id)
        results[t] = {"mAP": float(res["mAP"]), "top1": float(res["accs"][0])}

    out = {"ckpt": a.ckpt, "ignore_cam_id": a.ignore_cam_id, "epoch": ck["epoch"], "args": ck["args"], "results": results,
           "eval_size": [model.transform.min_size[0], model.transform.max_size],
           "train_history_last": ck["history"][-1]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

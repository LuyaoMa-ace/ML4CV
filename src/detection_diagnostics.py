"""How good is the detection half of a trained person-search model?

mAP in person search depends on two things: whether the people are detected at all, and whether the embedding ranks them
correctly. This script measures the first one on the PRW test (gallery) frames, with the same detector outputs that the
search evaluation uses, so that the two effects can be told apart.

Metrics (a detection is correct if IoU > 0.5 with a ground-truth person box, one detection per ground-truth box):
- AP@0.5 over all ground-truth person boxes (also the ones with an unknown identity, `pid == -2`);
- for several score thresholds: recall over all ground-truth boxes, recall over the boxes of the *query identities*
  (the only people that can ever be a correct search result), precision, and detections per image.

Usage: python -m src.detection_diagnostics --root <PRW> --ckpt <weights.pt> --out <summary.json>
"""
import argparse
import json
import os

import numpy as np
import torch

from .dataset import PRWDataset
from .inference import extract_gallery, load_model

IOU_THRESHOLD = 0.5
SCORE_THRESHOLDS = (0.05, 0.3, 0.5, 0.7, 0.8, 0.9)


def iou_matrix(a, b):
    """IoU between every box of `a` (n, 4) and every box of `b` (m, 4); boxes are [x1, y1, x2, y2]."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_one_image(dets, gt_boxes):
    """Greedy one-to-one matching, highest score first. `dets` is (n, 5) [x1, y1, x2, y2, score].

    Returns the scores sorted in decreasing order, a boolean "true positive" flag per sorted detection, and the
    (n, m) IoU matrix of the sorted detections with the ground-truth boxes.
    """
    order = np.argsort(-dets[:, 4])
    dets = dets[order]
    ious = iou_matrix(dets[:, :4], gt_boxes) if len(dets) and len(gt_boxes) else np.zeros((len(dets), len(gt_boxes)))
    taken = np.zeros(len(gt_boxes), dtype=bool)
    is_tp = np.zeros(len(dets), dtype=bool)
    for i in range(len(dets)):
        free = np.where(~taken, ious[i], -1.0) if len(gt_boxes) else np.empty(0)
        if len(free) and free.max() > IOU_THRESHOLD:
            j = int(free.argmax())
            taken[j] = True
            is_tp[i] = True
    return dets[:, 4], is_tp, ious


def average_precision(scores, is_tp, num_gt):
    """VOC-style AP (area under the monotone precision envelope) from all detections of all images."""
    if num_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[1.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))


def detection_metrics(gallery_dets, annotations, query_pids, thresholds=SCORE_THRESHOLDS):
    """`gallery_dets[i]`: (n, 5) detections of frame i; `annotations[i]`: dict with `boxes` (m, 4) and `pids` (m,)."""
    all_scores, all_tp = [], []
    found = {t: [] for t in thresholds}          # per ground-truth box: is it found by a detection with score >= t?
    tp_count = {t: 0 for t in thresholds}
    det_count = {t: 0 for t in thresholds}
    gt_is_query = []
    for dets, anno in zip(gallery_dets, annotations):
        gt = anno["boxes"]
        scores, is_tp, ious = match_one_image(dets, gt)
        all_scores.append(scores)
        all_tp.append(is_tp)
        gt_is_query.append(np.isin(anno["pids"], list(query_pids)))
        for t in thresholds:
            keep = scores >= t
            tp_count[t] += int(is_tp[keep].sum())
            det_count[t] += int(keep.sum())
            found[t].append((ious[keep] > IOU_THRESHOLD).any(axis=0) if keep.any() and len(gt) else np.zeros(len(gt), dtype=bool))
    is_query = np.concatenate(gt_is_query)
    num_gt = len(is_query)
    out = {"ap50": average_precision(np.concatenate(all_scores), np.concatenate(all_tp), num_gt),
           "num_gt_boxes": int(num_gt), "num_gt_boxes_of_query_identities": int(is_query.sum()),
           "num_frames": len(annotations), "thresholds": {}}
    for t in thresholds:
        f = np.concatenate(found[t])
        out["thresholds"][str(t)] = {
            "recall_all_boxes": float(f.mean()),
            "recall_query_identities": float(f[is_query].mean()) if is_query.any() else 0.0,
            "precision": tp_count[t] / max(det_count[t], 1),
            "detections_per_frame": det_count[t] / len(annotations)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_size", type=int, default=570, help="must match the value used for training")
    ap.add_argument("--min_size", type=int, default=None, help="override the input resolution used in training")
    ap.add_argument("--max_size", type=int, default=None)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = PRWDataset(a.root, "train", val_size=a.val_size)
    model, ck = load_model(a.ckpt, np.concatenate([x["pids"] for x in train.annotations]), device, a.min_size, a.max_size)
    gallery = PRWDataset(a.root, "test")
    query_pids = {int(p) for x in PRWDataset(a.root, "query").annotations for p in x["pids"]}
    dets, _ = extract_gallery(model, gallery, device)
    result = detection_metrics(dets, gallery.annotations, query_pids)
    result.update({"ckpt": os.path.basename(a.ckpt), "eval_size": [model.transform.min_size[0], model.transform.max_size], "epoch": ck["epoch"], "backbone": ck["args"].get("backbone", "resnet50"),
                   "reid_loss": ck["args"].get("reid_loss", "oim")})
    json.dump(result, open(a.out, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

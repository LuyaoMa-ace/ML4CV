"""Run a trained PersonSearchNet on gallery + queries and score it with `eval_search_prw`."""
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PRWDataset, collate_fn
from .model import PersonSearchNet
from .eval_function import eval_search_prw


def load_model(ckpt_path, train_pids, device, min_size=None, max_size=None):
    """Rebuild the exact architecture a checkpoint was trained with (backbone, re-ID loss) and load it.
    Checkpoints from before the ablation switches existed have no such keys and mean ResNet-50 + OIM.
    The input resolution is the training one unless min_size / max_size are given."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    a = ck.get("args", {})
    model = PersonSearchNet(train_pids, backbone=a.get("backbone", "resnet50"), reid_loss=a.get("reid_loss", "oim"),
                            backbone_weights=None, queue_size=a.get("queue_size", 5000), min_size=min_size or a.get("min_size", 800),
                            max_size=max_size or a.get("max_size", 1333)).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


@torch.no_grad()
def extract_gallery(model, dataset, device, batch_size=4, num_workers=2):
    """Returns gallery_dets (n x [x1, y1, x2, y2, score]) and gallery_feats (n x D) per image."""
    model.eval()
    dets, feats = [], []
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn)
    for images, _ in tqdm(loader, desc="gallery"):
        for out in model.detect([im.to(device) for im in images]):
            boxes, scores = out["boxes"].cpu().numpy(), out["scores"].cpu().numpy()
            dets.append(np.concatenate([boxes, scores[:, None]], axis=1).astype(np.float32))
            feats.append(out["embeds"].cpu().numpy().astype(np.float32))
    return dets, feats


@torch.no_grad()
def extract_queries(model, dataset, device, batch_size=8, num_workers=2):
    """One L2-normalised feature per query, taken on the query box in the full scene."""
    model.eval()
    feats = []
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn)
    for images, targets in tqdm(loader, desc="query"):
        out = model.embed_boxes([im.to(device) for im in images], [t["boxes"].to(device) for t in targets])
        feats.extend(o.cpu().numpy().astype(np.float32) for o in out)
    return feats


def evaluate(model, root, device, det_thresh=0.5, ignore_cam_id=True, cache=None):
    """mAP / top-1 on the PRW test set. `cache` (dict) lets you re-score with other det_thresh for free."""
    gallery, query = PRWDataset(root, "test"), PRWDataset(root, "query")
    if cache is None or "gallery" not in cache:
        cache = {} if cache is None else cache
        cache["gallery"] = extract_gallery(model, gallery, device)
        cache["query"] = extract_queries(model, query, device)
    dets, feats = cache["gallery"]
    res = eval_search_prw(gallery, query, dets, feats, cache["query"], det_thresh, ignore_cam_id)
    return res, cache

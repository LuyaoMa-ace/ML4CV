"""Train the person-search baseline.  Example (Kaggle):
    python -m src.train --root <PRW root> --epochs 12 --out weights/baseline.pt
Re-running with the same --out resumes from the last finished epoch.
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import PRWDataset, RandomHorizontalFlip, collate_fn, find_prw_root
from .model import PersonSearchNet


def to_device(images, targets, device):
    return [im.to(device) for im in images], [{k: v.to(device) for k, v in t.items()} for t in targets]


@torch.no_grad()
def validate(model, loader, device):
    """Mean training-style loss on the held-out val frames (model stays in train mode so losses exist)."""
    model.train()
    oim_state = {k: v.clone() for k, v in model.roi_heads.oim.state_dict().items()}  # val must not touch OIM memory
    total, n = {}, 0
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        for k, v in model(images, targets).items():
            total[k] = total.get(k, 0.0) + float(v.detach())
        n += 1
    model.roi_heads.oim.load_state_dict(oim_state)
    return {k: v / n for k, v in total.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default="weights/baseline.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "resnet101", "wide_resnet50_2", "wide_resnet101_2"])
    ap.add_argument("--reid_loss", default="oim", choices=["oim", "softmax", "arcface"])
    ap.add_argument("--queue_size", type=int, default=5000,
                    help="OIM queue of unlabelled features (SeqNet uses 500 on PRW, 5000 on CUHK-SYSU)")
    ap.add_argument("--arc_scale", type=float, default=30.0, help="ArcFace logit scale")
    ap.add_argument("--arc_margin", type=float, default=0.5, help="ArcFace additive angular margin, radians")
    ap.add_argument("--backbone_weights", default="imagenet", choices=["imagenet", "coco", "none"])
    ap.add_argument("--min_size", type=int, default=800, help="short side of the resized image")
    ap.add_argument("--max_size", type=int, default=1333, help="maximum long side of the resized image")
    ap.add_argument("--oim_weight", type=float, default=1.0)
    ap.add_argument("--val_size", type=int, default=570)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = a.root or find_prw_root()
    train_ds = PRWDataset(root, "train", RandomHorizontalFlip(0.5), val_size=a.val_size)
    val_ds = PRWDataset(root, "val", RandomHorizontalFlip(0.0), val_size=a.val_size)
    pids = np.concatenate([x["pids"] for x in train_ds.annotations])
    print(f"train {len(train_ds)} val {len(val_ds)} labelled ids {len(set(pids[pids >= 0]))}")

    model = PersonSearchNet(pids, backbone=a.backbone, reid_loss=a.reid_loss, min_size=a.min_size, max_size=a.max_size,
                            arc_scale=a.arc_scale, arc_margin=a.arc_margin, queue_size=a.queue_size,
                            backbone_weights=None if a.backbone_weights == "none" else a.backbone_weights).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=5e-4)
    loader = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=a.workers, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, a.batch_size, num_workers=a.workers, collate_fn=collate_fn)
    total_steps, warmup = a.epochs * len(loader), 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / total_steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start, history = 0, []
    if os.path.exists(a.out):
        ck = torch.load(a.out, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, history = ck["epoch"], ck["history"]
        print("resumed from epoch", start)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    for epoch in range(start, a.epochs):
        model.train(); t0 = time.time(); run = {}
        for i, (images, targets) in enumerate(loader):
            images, targets = to_device(images, targets, device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                losses = model(images, targets)
            losses["loss_oim"] = losses["loss_oim"] * a.oim_weight
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in losses.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
            if i % 100 == 0:
                print(f"ep {epoch} it {i}/{len(loader)} loss {float(loss.detach()):.3f} oim {float(losses['loss_oim'].detach()):.3f}", flush=True)
        train_l = {k: v / len(loader) for k, v in run.items()}
        val_l = validate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train": train_l, "val": val_l})
        print(f"epoch {epoch + 1} {time.time() - t0:.0f}s train {sum(train_l.values()):.3f} val {sum(val_l.values()):.3f}", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "history": history, "args": vars(a)}, a.out)


if __name__ == "__main__":
    main()

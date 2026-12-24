"""Person search baseline: Faster R-CNN (ResNet-50 FPN) + re-ID embedding head trained with OIM loss.

One backbone, one RPN, one box head. The 1024-d box-head feature of every RoI feeds
  - the usual classifier / box regressor (person vs background), and
  - a linear re-ID embedding (L2-normalised) trained with the OIM loss (Xiao et al., CVPR 2017).
At test time the same embedding is read for every detected box (gallery) and for the query box.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, ResNet101_Weights, resnet101, wide_resnet50_2, Wide_ResNet50_2_Weights, wide_resnet101_2, Wide_ResNet101_2_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, FasterRCNN
from torchvision.ops import misc as misc_nn_ops
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss


class OIMLoss(nn.Module):
    """Online Instance Matching loss.

    - `lut`  (num_ids x D): one running-mean prototype per labelled identity, updated every step.
    - `queue` (queue_size x D): circular buffer of features of unlabelled people (pid < 0), used
      as extra negatives only.
    Labelled features are classified against [lut; queue] with a temperature-scaled softmax.
    """

    normalized_input = True  # expects L2-normalised features

    def __init__(self, num_ids, dim=256, queue_size=5000, momentum=0.5, temperature=0.1):
        super().__init__()
        self.momentum = momentum
        self.scale = 1.0 / temperature
        self.register_buffer("lut", torch.zeros(num_ids, dim))
        self.register_buffer("queue", torch.zeros(queue_size, dim))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.num_ids = num_ids

    def forward(self, feats, idx):
        """feats: (N, D) L2-normalised; idx: (N,) in [0, num_ids) for labelled, -1 for unlabelled."""
        labelled = idx >= 0
        loss = feats.new_zeros(())
        if labelled.any():
            x = feats[labelled]
            # clone: the buffers are updated in place below, after autograd has saved them
            logits = self.scale * torch.cat([x @ self.lut.clone().t(), x @ self.queue.clone().t()], dim=1)
            loss = F.cross_entropy(logits, idx[labelled])
        self._update(feats.detach(), idx)
        return loss

    @torch.no_grad()
    def _update(self, feats, idx):
        for f, i in zip(feats[idx >= 0], idx[idx >= 0]):
            self.lut[i] = F.normalize(self.momentum * self.lut[i] + (1 - self.momentum) * f, dim=0)
        un = feats[idx < 0]
        n, size = len(un), self.queue.shape[0]
        if n:
            pos = (self.ptr + torch.arange(n, device=un.device)) % size
            self.queue[pos] = un
            self.ptr.copy_((self.ptr + n) % size)


class SoftmaxReIDLoss(nn.Module):
    """Ablation: plain identity classification instead of OIM.

    A linear classifier over the labelled identities, trained with cross-entropy on the raw
    (un-normalised) embedding. People without an identity (pid < 0) are ignored: there is no
    lookup table and no queue. At test time the embedding is L2-normalised, exactly as for OIM.
    """

    normalized_input = False

    def __init__(self, num_ids, dim=256):
        super().__init__()
        self.fc = nn.Linear(dim, num_ids)

    def forward(self, feats, idx):
        labelled = idx >= 0
        if not labelled.any():
            return feats.new_zeros(())
        return F.cross_entropy(self.fc(feats[labelled]), idx[labelled])


class ArcFaceReIDLoss(nn.Module):
    """Ablation: ArcFace (Deng et al., CVPR 2019), softmax with an additive angular margin.

    Embeddings and class weights are L2-normalised, so the logits are scale * cos(angle). The angle to the own
    identity is increased by `margin` before the cross-entropy. As for the softmax loss, people without an
    identity (pid < 0) are ignored.
    """

    normalized_input = True

    def __init__(self, num_ids, dim=256, scale=30.0, margin=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ids, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale, self.margin = scale, margin

    def forward(self, feats, idx):
        labelled = idx >= 0
        if not labelled.any():
            return feats.new_zeros(())
        target = idx[labelled]
        # the whole loss in full precision: under AMP the matrix product would be float16 (too coarse near cos = 1)
        # while other operations stay float32, and mixing the two makes scatter fail
        with torch.autocast(feats.device.type, enabled=False):
            cos = feats[labelled].float() @ F.normalize(self.weight.float(), dim=1).t()
            own = cos.gather(1, target[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
            m = self.margin
            with_margin = own * math.cos(m) - torch.sqrt(1 - own ** 2) * math.sin(m)  # cos(angle + m)
            # past angle = pi - m, cos(angle + m) would rise again: continue with a decreasing linear penalty instead
            with_margin = torch.where(own > math.cos(math.pi - m), with_margin, own - m * math.sin(m))
            return F.cross_entropy(self.scale * cos.scatter(1, target[:, None], with_margin), target)


class ReIDRoIHeads(RoIHeads):
    """torchvision RoIHeads + an embedding branch on the box-head feature."""

    def set_reid(self, embed, reid_loss, pid_to_idx):
        self.embed = embed
        self.oim = reid_loss  # historical name, kept so old checkpoints (OIM) still load
        self.register_buffer("pid_to_idx", pid_to_idx)

    def _embed(self, features, boxes, image_shapes):
        x = self.box_head(self.box_roi_pool(features, boxes, image_shapes))
        return F.normalize(self.embed(x), dim=1)

    def forward(self, features, proposals, image_shapes, targets=None):
        if not self.training:
            raise RuntimeError("use PersonSearchNet.detect / .embed_boxes at test time")
        proposals, matched_idxs, labels, regression_targets = self.select_training_samples(proposals, targets)
        x = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        class_logits, box_regression = self.box_predictor(x)
        loss_cls, loss_box = fastrcnn_loss(class_logits, box_regression, labels, regression_targets)

        # Re-ID loss on the positive proposals only (people, IoU >= 0.5 with a GT box).
        pids = torch.cat([t["pids"][m] for t, m in zip(targets, matched_idxs)])
        positive = torch.cat(labels) > 0
        raw = pids[positive]
        idx = torch.where(raw >= 0, self.pid_to_idx[raw.clamp(min=0)], torch.full_like(raw, -1))
        emb = self.embed(x[positive])
        if self.oim.normalized_input:
            emb = F.normalize(emb, dim=1)
        loss_oim = self.oim(emb, idx) if len(emb) else x.new_zeros(())
        return [], {"loss_classifier": loss_cls, "loss_box_reg": loss_box, "loss_oim": loss_oim}


def build_detector(backbone, backbone_weights, **kwargs):
    """Faster R-CNN with a ResNet / Wide-ResNet FPN backbone (2 classes: person / background).
    "coco": with ResNet-50 the whole COCO detector is used. torchvision has no COCO detector for the other backbones,
    so they get an ImageNet backbone plus the COCO weights of the FPN, RPN and box head of the ResNet-50 detector."""
    assert backbone in ("resnet50", "resnet101", "wide_resnet50_2", "wide_resnet101_2")
    assert backbone_weights in ("imagenet", "coco", None)
    if backbone == "resnet50":
        if backbone_weights == "coco":
            det = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
            det.roi_heads.box_predictor = FastRCNNPredictor(1024, 2)
            return det
        wb = ResNet50_Weights.IMAGENET1K_V1 if backbone_weights == "imagenet" else None
        return fasterrcnn_resnet50_fpn(weights=None, weights_backbone=wb, num_classes=2, **kwargs)
    # same recipe torchvision uses for ResNet-50: frozen BN + first layers frozen when pretrained
    trained = backbone_weights in ("imagenet", "coco")
    net_fn, weights = {"resnet101": (resnet101, ResNet101_Weights.IMAGENET1K_V1),
                       "wide_resnet50_2": (wide_resnet50_2, Wide_ResNet50_2_Weights.IMAGENET1K_V1),
                       "wide_resnet101_2": (wide_resnet101_2, Wide_ResNet101_2_Weights.IMAGENET1K_V1)}[backbone]
    net = net_fn(weights=weights if trained else None,
                 norm_layer=misc_nn_ops.FrozenBatchNorm2d if trained else nn.BatchNorm2d)
    det = FasterRCNN(_resnet_fpn_extractor(net, 3 if trained else 5), num_classes=2, **kwargs)
    if backbone_weights == "coco":
        _load_coco_detection_layers(det)
    return det


def _load_coco_detection_layers(det):
    """Copy FPN, RPN and box head from the COCO ResNet-50 detector: all ResNets give the FPN the same channel
    widths, so the shapes match. The class / box predictor stays new (2 classes)."""
    coco = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).state_dict()
    keep = {k: v for k, v in coco.items() if k.startswith(("backbone.fpn.", "rpn.", "roi_heads.box_head."))}
    result = det.load_state_dict(keep, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys


class PersonSearchNet(nn.Module):
    def __init__(self, train_pids, embed_dim=256, backbone="resnet50", backbone_weights="imagenet",
                 reid_loss="oim", queue_size=5000, oim_momentum=0.5, oim_temperature=0.1,
                 det_score_thresh=0.05, min_size=800, max_size=1333, arc_scale=30.0, arc_margin=0.5, **frcnn_kwargs):
        super().__init__()
        assert reid_loss in ("oim", "softmax", "arcface")
        det = build_detector(backbone, backbone_weights, **frcnn_kwargs)
        self.transform, self.backbone, self.rpn = det.transform, det.backbone, det.rpn
        # input resolution: images are resized so that the short side is min_size, the long side at most max_size
        self.transform.min_size, self.transform.max_size = (min_size,), max_size
        # swap in our RoIHeads, reusing all the pretrained / configured sub-modules
        old = det.roi_heads
        self.roi_heads = ReIDRoIHeads(
            old.box_roi_pool, old.box_head, old.box_predictor,
            fg_iou_thresh=0.5, bg_iou_thresh=0.5, batch_size_per_image=512, positive_fraction=0.25,
            bbox_reg_weights=None, score_thresh=det_score_thresh, nms_thresh=old.nms_thresh,
            detections_per_img=old.detections_per_img)

        pids = sorted({int(p) for p in train_pids if p >= 0})
        pid_to_idx = torch.full((max(pids) + 1,), -1, dtype=torch.long)
        pid_to_idx[torch.tensor(pids)] = torch.arange(len(pids))
        embed = nn.Linear(old.box_head.fc7.out_features, embed_dim)
        if reid_loss == "oim":
            loss_module = OIMLoss(len(pids), embed_dim, queue_size, oim_momentum, oim_temperature)
        elif reid_loss == "arcface":
            loss_module = ArcFaceReIDLoss(len(pids), embed_dim, arc_scale, arc_margin)
        else:
            loss_module = SoftmaxReIDLoss(len(pids), embed_dim)
        self.roi_heads.set_reid(embed, loss_module, pid_to_idx)

    def forward(self, images, targets):
        """Training: returns a dict of losses."""
        images, targets = self.transform(images, targets)
        features = self.backbone(images.tensors)
        proposals, rpn_losses = self.rpn(images, features, targets)
        _, roi_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
        return {**rpn_losses, **roi_losses}

    @torch.no_grad()
    def detect(self, images):
        """Gallery side. Returns per image: boxes (n, 4) in original pixels, scores (n,), embeds (n, D)."""
        orig = [im.shape[-2:] for im in images]
        images, _ = self.transform(images)
        features = self.backbone(images.tensors)
        proposals, _ = self.rpn(images, features)
        rh = self.roi_heads
        x = rh.box_head(rh.box_roi_pool(features, proposals, images.image_sizes))
        logits, reg = rh.box_predictor(x)
        boxes, scores, _ = rh.postprocess_detections(logits, reg, proposals, images.image_sizes)
        embeds = rh._embed(features, boxes, images.image_sizes)
        out, start = [], 0
        for b, s, size_in, size_out in zip(boxes, scores, images.image_sizes, orig):
            e = embeds[start:start + len(b)]
            start += len(b)
            ratio = torch.tensor([size_out[1] / size_in[1], size_out[0] / size_in[0]] * 2, device=b.device)
            out.append({"boxes": b * ratio, "scores": s, "embeds": e})
        return out

    @torch.no_grad()
    def embed_boxes(self, images, boxes):
        """Query side. `boxes`: list of (k, 4) tensors in original pixels. Returns list of (k, D)."""
        targets = [{"boxes": b} for b in boxes]
        images, targets = self.transform(images, targets)
        features = self.backbone(images.tensors)
        embeds = self.roi_heads._embed(features, [t["boxes"] for t in targets], images.image_sizes)
        return list(embeds.split([len(b) for b in boxes]))

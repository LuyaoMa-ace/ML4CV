# ML4CV Assignment: Person Search on PRW

Student: 0001178576, Luyao Ma, luyao.ma@studio.unibo.it

A single network detects people in full scene images and embeds each detection for re-identification
(Faster R-CNN + FPN with a 256-d re-ID head). Three re-ID losses (OIM, softmax, ArcFace), four backbones
(ResNet-50/101, Wide-ResNet-50-2/101-2), two initialisations (ImageNet, COCO) and two input resolutions are compared on the PRW test set.

**Final model** (best person-search mAP on a validation set of 570 held-out training frames): ArcFace (scale 16, margin 0.5), COCO-pretrained ResNet-50 detector, 1080x1920 — **31.2 mAP / 55.0 top-1** on the PRW test set.

## Project structure
- `main.ipynb`: the notebook to read. Explanations, results, ablations, qualitative results (inference only, training disabled; outputs are saved in the file).
- `src/`: dataset, model, training, inference and evaluation code (`eval_function.py` is the function provided with the assignment, unchanged).
- `cluster/`: the SLURM scripts used for training and scoring on the DISI cluster.
- `results/`: `NAME.final.json` (mAP / top-1 on the PRW test set at four detection thresholds, `ignore_cam_id=False`), `NAME.history.json` (per-epoch training and validation losses) and `NAME.detdiag.json` (detection AP, recall and precision on the gallery frames, written by `src/detection_diagnostics.py`) for the main models; `NAME.val.json` is the validation score used for model selection (`src/val_search.py`).
- `figures/`: figures produced by the notebook.
- `weights/`: model weights (not in the repository, see below).

## Results (PRW test set, detection threshold 0.5, `ignore_cam_id=False`)

| model | backbone | re-ID loss | epochs | mAP (%) | top-1 (%) |
|---|---|---|---|---|---|
| baseline (Kaggle) | ResNet-50 | OIM | 12 | 18.77 | 36.51 |
| oim12 | ResNet-50 | OIM | 12 | 18.70 | 36.90 |
| oim24 | ResNet-50 | OIM | 24 | 21.17 | 40.16 |
| r101 | ResNet-101 | OIM | 12 | 21.22 | 39.04 |
| softmax | ResNet-50 | softmax | 12 | 28.61 | 52.50 |
| sm_coco | ResNet-50, COCO-pretrained detector | softmax | 12 | 29.81 | 53.52 |
| r101_sm | ResNet-101 | softmax | 12 | 31.10 | 55.81 |
| wide_sm | Wide-ResNet-50-2 | softmax | 12 | 28.83 | 51.05 |
| softmax_hr | ResNet-50, 1080x1920 | softmax | 12 | 31.03 | 53.38 |
| sm_coco_hr | ResNet-50 COCO, 1080x1920 | softmax | 12 | 33.01 | 56.05 |
| compound | Wide-ResNet-101-2, 1080x1920 | softmax | 12 | 32.88 | 55.96 |
| arc_s16 | ResNet-50 | ArcFace (s=16, m=0.5) | 12 | 26.54 | 49.98 |
| **arc_s16_hr** (final) | ResNet-50 COCO, 1080x1920 | ArcFace (s=16, m=0.5) | 12 | 31.22 | 54.98 |

The table shows seed 0. Over three seeds (mean): softmax 28.65 / 51.42, sm_coco 29.43 / 52.91, sm_coco_hr 32.64 / 56.30. The other configurations, including the final model, are single runs.

The final model is not the best on the test set: configurations that validation ranks lower reach about 33 mAP. Validation identities are also training identities, and the validation criterion was added after many test scores had been seen. The learning rate (three values per loss) and the ArcFace scale and margin were tried on validation; OIM parameters, batch size and epochs were not tuned. See the notebook for all runs and the discussion.

## How to run
`main.ipynb` only loads precomputed results and does not train. Open it from the repository root; to re-execute it, set `PRW_ROOT` to the folder that contains `frames/`, `annotations/` and `query_info.txt`, and install `requirements.txt`.
Re-running every cell needs the files that are not in the repository: `results/NAME.top10.json` (ranked hits per query) and `weights/arc_s16_hr.pt` or, as a fallback, `weights/softmax_ep12.pt` (for the demo of Section 8). The demo cell is skipped when the weights are absent.

To reproduce a model (GPU needed):
```bash
python -m src.train --root <PRW> --out weights/NAME.pt --reid_loss {oim,softmax,arcface} --backbone {resnet50,resnet101,wide_resnet50_2,wide_resnet101_2} [--arc_scale 16 --arc_margin 0.5] [--lr 0.003] [--backbone_weights coco] [--min_size 1080 --max_size 1920]
python -m src.val_search --root <PRW> --ckpt weights/NAME.pt --out results/NAME.val.json
python -m src.evaluate --root <PRW> --ckpt weights/NAME.pt --out results/NAME.final.json --top10_out results/NAME.top10.json
```
`cluster/train.sbatch` and `cluster/eval.sbatch` wrap these commands for SLURM.

## Weights
[Google Drive folder](https://drive.google.com/drive/folders/1bO2vvpSkGMQy-ZejYcKBnf6pAi08jww3?usp=drive_link) (public, no login needed). The final model is `arc_s16_hr.pt` (167 MB): put it into `weights/` to run the demo of Section 8. The files hold only the model weights, training arguments, epoch and loss history; `SHA256SUMS.txt` lists their checksums.

## References and borrowed code
- Zheng et al., Person Re-identification in the Wild, CVPR 2017 (PRW).
- Deng et al., ArcFace: Additive Angular Margin Loss for Deep Face Recognition, CVPR 2019.
- Xiao et al., Joint Detection and Identification Feature Learning for Person Search, CVPR 2017 (OIM loss).
- torchvision's Faster R-CNN (backbone, RPN, box head, `RoIHeads`) is used as a library and subclassed in `src/model.py`; the rest of the code was written for this assignment. `src/eval_function.py` is the function provided by the instructor. No repository was cloned.

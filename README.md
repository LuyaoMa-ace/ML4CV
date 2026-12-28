# ML4CV Assignment: Person Search on PRW

Student: 0001178576, Luyao Ma, luyao.ma@studio.unibo.it

A single network detects people in full scene images and embeds each detection for re-identification
(Faster R-CNN + FPN with a 256-d re-ID head). Three re-ID losses (OIM, softmax, ArcFace), four backbones
(ResNet-50/101, Wide-ResNet-50-2/101-2), two initialisations (ImageNet, COCO) and two input resolutions are compared on the PRW test set.

**Final model** (best person-search mAP on a validation set of 570 held-out training frames): ArcFace (scale 16, margin 0.5), COCO-pretrained ResNet-50 detector, 1080x1920 — **34.6 mAP / 72.6 top-1** on the PRW test set.

## Project structure
- `main.ipynb`: the notebook to read. Explanations, results, ablations, qualitative results (inference only, training disabled; outputs are saved in the file).
- `src/`: dataset, model, training, inference and evaluation code (`eval_function.py` is the function provided with the assignment, unchanged).
- `cluster/`: the SLURM scripts used for training and scoring on the DISI cluster.
- `results/`: `NAME.final.json` (mAP / top-1 on the PRW test set at four detection thresholds, `ignore_cam_id=True`), `NAME.history.json` (per-epoch training and validation losses) and `NAME.detdiag.json` (detection AP, recall and precision on the gallery frames, written by `src/detection_diagnostics.py`) for the main models; `NAME.val.json` is the validation score used for model selection (`src/val_search.py`). `cross_camera.json` holds the supplementary scores with `ignore_cam_id=False`.
- `figures/`: figures produced by the notebook.
- `weights/`: model weights (not in the repository, see below).

## Results (PRW test set, detection threshold 0.5, `ignore_cam_id=True`)

| model | backbone | re-ID loss | epochs | mAP (%) | top-1 (%) |
|---|---|---|---|---|---|
| baseline (Kaggle) | ResNet-50 | OIM | 12 | 21.42 | 50.07 |
| oim12 | ResNet-50 | OIM | 12 | 21.12 | 49.83 |
| oim_q500 | ResNet-50 | OIM, queue 500 | 12 | 25.69 | 58.58 |
| oim24 | ResNet-50 | OIM | 24 | 23.77 | 55.18 |
| r101 | ResNet-101 | OIM | 12 | 23.85 | 53.18 |
| softmax | ResNet-50 | softmax | 12 | 31.89 | 71.66 |
| sm_coco | ResNet-50, COCO-pretrained detector | softmax | 12 | 33.09 | 72.44 |
| r101_sm | ResNet-101 | softmax | 12 | 34.09 | 72.48 |
| wide_sm | Wide-ResNet-50-2 | softmax | 12 | 32.01 | 68.84 |
| softmax_hr | ResNet-50, 1080x1920 | softmax | 12 | 34.53 | 73.26 |
| sm_coco_hr | ResNet-50 COCO, 1080x1920 | softmax | 12 | 36.43 | 74.82 |
| compound | Wide-ResNet-101-2, 1080x1920 | softmax | 12 | 36.30 | 72.34 |
| arc_s16 | ResNet-50 | ArcFace (s=16, m=0.5) | 12 | 29.52 | 65.97 |
| **arc_s16_hr** (final) | ResNet-50 COCO, 1080x1920 | ArcFace (s=16, m=0.5) | 12 | 34.57 | 72.58 |

The table shows seed 0. Over three seeds (mean): softmax 31.95 / 69.96, sm_coco 32.66 / 72.26, sm_coco_hr 35.99 / 75.19. The other configurations, including the final model, are single runs.

The final model is not the best on the test set: configurations that validation ranks lower reach up to 36.5 mAP. Validation identities are also training identities, and the validation criterion was added after many test scores had been seen. The learning rate (three values per loss), the ArcFace scale and margin and the OIM queue size were tried on validation; other OIM parameters, batch size and epochs were not tuned. See the notebook for all runs, the cross-camera variant and the comparison with published results.

## How to run
Run it **locally** (no Colab or Kaggle needed; a CPU is enough). In the Virtuale submission the folders are zipped: first unzip `src.zip`, `results.zip` and `cluster.zip` next to `main.ipynb`. Then install the requirements and Jupyter (`pip install -r requirements.txt jupyter`).

`main.ipynb` only loads precomputed results and does not train. Open it from the project root; to re-execute it, set `PRW_ROOT` to the folder that contains `frames/`, `annotations/` and `query_info.txt`, and install `requirements.txt`.
Re-running every cell needs the files that are not in the repository: `results/NAME.top10.json` (ranked hits per query) and `weights/arc_s16_hr.pt` or, as a fallback, `weights/softmax.pt` (for the demo of Section 8). The demo cell is skipped when the weights are absent.

To reproduce a model (GPU needed):
```bash
python -m src.train --root <PRW> --out weights/NAME.pt --reid_loss {oim,softmax,arcface} --backbone {resnet50,resnet101,wide_resnet50_2,wide_resnet101_2} [--arc_scale 16 --arc_margin 0.5] [--lr 0.003] [--queue_size 500] [--backbone_weights coco] [--min_size 1080 --max_size 1920]
python -m src.val_search --root <PRW> --ckpt weights/NAME.pt --out results/NAME.val.json
python -m src.evaluate --root <PRW> --ckpt weights/NAME.pt --out results/NAME.final.json --top10_out results/NAME.top10.json
```
`cluster/train.sbatch` and `cluster/eval.sbatch` wrap these commands for SLURM.

## Weights
* [Institutional OneDrive folder](https://liveunibo-my.sharepoint.com/:f:/g/personal/luyao_ma_studio_unibo_it/cgomoo-W1L3kSYk8ssEpfg0HEgUDhL7gGuSSnfFIWOb5QV0pOA) (sign in with a University of Bologna account; the university does not allow anonymous links).
* [Public mirror on Google Drive](https://drive.google.com/drive/folders/1bO2vvpSkGMQy-ZejYcKBnf6pAi08jww3?usp=drive_link) (same files, no login needed).

The final model is `arc_s16_hr.pt` (167 MB): put it into `weights/` to run the demo of Section 8. The files hold only the model weights, training arguments, epoch and loss history; `SHA256SUMS.txt` lists their checksums.

## References and borrowed code
- Zheng et al., Person Re-identification in the Wild, CVPR 2017 (PRW).
- Deng et al., ArcFace: Additive Angular Margin Loss for Deep Face Recognition, CVPR 2019.
- Xiao et al., Joint Detection and Identification Feature Learning for Person Search, CVPR 2017 (OIM loss).
- torchvision's Faster R-CNN (backbone, RPN, box head, `RoIHeads`) is used as a library and subclassed in `src/model.py`; the rest of the code was written for this assignment. `src/eval_function.py` is the function provided by the instructor. No repository was cloned.

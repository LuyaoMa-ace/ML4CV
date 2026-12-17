# Running on the DISI cluster (giano, SLURM)

One-time setup (on giano, not on the Mac):
```bash
BASE=/scratch.hpc/luyao.ma/ml4cv
mkdir -p $BASE/{data,logs,runs,torch_home} && cd $BASE
git clone https://github.com/LuyaoMa-ace/ML4CV.git
python3 -m venv venv_ml4cv && source venv_ml4cv/bin/activate
pip install --upgrade pip && pip install -r ML4CV/requirements.txt
# pretrained weights: download on the login node (compute nodes may have no internet)
export TORCH_HOME=$BASE/torch_home
python -c "from torchvision.models import ResNet50_Weights as A, ResNet101_Weights as B; A.IMAGENET1K_V1.get_state_dict(); B.IMAGENET1K_V1.get_state_dict()"
```
Copy the PRW dataset (the folder that contains `frames/`, `annotations/`, `frame_train.mat`, ...) into `$BASE/data/`.

Run an experiment: see the header of `train.sbatch`. Results land in `$BASE/runs/NAME.pt` and `NAME.eval.json`.

# Eff-GRot: Efficient and Generalizable Rotation Estimation with Transformers

<p align="center">
  <a href="https://openaccess.thecvf.com/content/WACV2026/papers/Mathioulakis_Eff-GRot_Efficient_and_Generalizable_Rotation_Estimation_with_Transformers_WACV_2026_paper.pdf">
    <img src="https://img.shields.io/badge/Paper-WACV%202026-blue">
  </a>
</p>

<p align="center">
  <img src="assets/architecture.png" width="1200">
</p>



## Installation

### Create environment
```bash
conda env create -f environment.yml
conda activate eff-grot
```
### Install Pytorch (2.10.0)
```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
```

### Install dependencies
```bash
pip install -r requirements.txt
```

## Datasets

All datasets are expected under `Datasets/` in the repository root.

### Evaluation

**LINEMOD** can be downloaded as `linemod.tar.gz` from the [Gen6D Google Drive](https://drive.google.com/drive/folders/16AaqgeaLAFiZiFwquBM3qWXxVFbjBx9D?usp=sharing). The archive extracts to `data/LINEMOD`, which should be moved to `Datasets/LINEMOD`:
```bash
tar -xf linemod.tar.gz
mkdir -p Datasets && mv data/LINEMOD Datasets/LINEMOD
```
The YOLOv5 detections used to crop the LINEMOD query images (from [OnePose++](https://github.com/zju3dv/OnePose_Plus_Plus)) are included in `assets/yolo_detection`.

The **CO3D v1** category archives can be obtained directly from the [Meta AI download page](https://ai.meta.com/datasets/co3d-downloads/). Evaluation uses the `test_known` frames of the categories ball, book, couch, frisbee, hotdog, kite, remote, sandwich, skateboard and suitcase.

### Training

**Google Scanned Objects**: we use the renderings provided by [IBRNet](https://github.com/googleinterns/IBRNet):
```bash
pip install gdown
gdown 1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE
unzip google_scanned_objects_renderings.zip -d Datasets/
```

**ShapeNet**: the training renderings were obtained from the [Gen6D repository](https://github.com/liuyuan-pal/Gen6D) (the original download links have since been removed).

**SUN397** is used for random background augmentation. Any copy of the images placed under `Datasets/SUN397` works, e.g. the original archive or an export of the [Hugging Face mirror](https://huggingface.co/datasets/tanganke/sun397):
```bash
pip install datasets
```
```python
import os
from datasets import load_dataset

os.makedirs("Datasets/SUN397", exist_ok=True)
ds = load_dataset("tanganke/sun397", split="train", streaming=True).shuffle(seed=0, buffer_size=5000)
for i, example in enumerate(ds.take(5000)):
    example["image"].convert("RGB").save(f"Datasets/SUN397/{i:05d}.jpg")
```

The `Datasets` directory should be organized as follows:

```text
Datasets/
├── LINEMOD/
│   ├── ape/
│   └── ...
├── CO3D/
│   ├── ball/
│   └── ...
├── google_scanned_objects/
│   ├── 0CVcQy3RjJ6/
│   └── ...
├── shapenet/
│   ├── 02691156/
│   └── ...
├── shapenet_val/
└── SUN397/
```


## Pretrained checkpoint

The pretrained weights used for the paper are available as `model.safetensors` in the [Eff-GRot Hugging Face repository](https://huggingface.co/fanismathioulakis/eff-grot). Download the weights and configuration with:
```bash
hf download fanismathioulakis/eff-grot model.safetensors config.json \
  --local-dir ckpts/eff-grot
```

## Training
```bash
python main.py \
  --n_objects 10 \
  --exp_name eff-grot \
  --train gso shapenet \
  --epochs 3000 \
  --lr 1e-5 \
  --n_reference 64 \
  --img_size 64 \
  --rot_aug \
  --in_plane_rot 30
```
This writes the checkpoint to `ckpts/3000ep_eff-grot/checkpoint.pth`.

## Evaluation
For evaluating on LINEMOD and CO3D use:
```bash
python eval.py --dataset linemod --checkpoint ckpts/eff-grot/model.safetensors --verbose
python eval.py --dataset co3d --checkpoint ckpts/eff-grot/model.safetensors --verbose
```
Each dataset defaults to the settings used in the paper (LINEMOD: 64 references, FPS reference selection, allocentric poses and in-plane reference augmentation; CO3D: 19 randomly selected references). These can be overridden, e.g. `--n_reference 9` or `--no-fps`.

## Citation
```text
@inproceedings{mathioulakis2026eff,
  title={Eff-GRot: Efficient and Generalizable Rotation Estimation with Transformers},
  author={Mathioulakis, Fanis and Radevski, Gorjan and Tuytelaars, Tinne},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={412--421},
  year={2026}
}
```

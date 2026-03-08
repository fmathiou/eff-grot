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

The training datasets (**Google Scanned Objects** and **ShapeNet**), as well as the evaluation dataset (**LINEMOD**), were obtained from the [Gen6D repository](https://github.com/liuyuan-pal/Gen6D). 

The **CO3D** dataset can be obtained directly from [Meta AI](https://ai.meta.com/datasets/CO3D-dataset/).

The `Datasets` directory should be organized as follows:

```text
Datasets/
├── google_scanned_objects/
│   ├── 0CVcQy3RjJ6/
│   └── ...
├── shapenet/
│   ├── 02691156/
│   └── ...
├── LINEMOD/
│   ├── ape/
│   └── ...
├── yolo_detection/
└── CO3D/
    ├── ball/
    └── ...
```


## Training
```text
python main.py --n_objects 10 --exp_name ckpt_dir  --train gso shapenet --ep 3000  --pretrained_weights dinov2_small --lr 1e-5  --n_reference 64 --img_size 64 --rot_aug 
```

## Evaluation
For evaluting on LINEMOD use:
```text
 python eval.py --dataset linemod  --model ckpt_dir  --pretrained_weights dino_small --n_reference  64  --img_size 64  --use_allo   --vae stable_diffusion  --degree 15  --verbose   --in_plane_aug --fps
```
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

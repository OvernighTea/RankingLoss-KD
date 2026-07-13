
# Enhancing Logits Distillation with Plug&Play Kendall's τ Ranking Loss

Official code release for the paper **"Enhancing Logits Distillation with Plug&Play Kendall's τ Ranking Loss"** (ICML 2025, Poster).

[![arXiv](https://img.shields.io/badge/arXiv-2409.17823-b31b1b.svg)](https://arxiv.org/abs/2409.17823)

> Yuchen Guan, Runxi Cheng, Kang Liu, Chun Yuan

The code is built on top of [mdistiller](https://github.com/megvii-research/mdistiller).

## Overview

Knowledge distillation typically minimizes the Kullback–Leibler (KL) divergence between teacher and student logits. However, the gradients induced by KL divergence scale with the magnitude of the teacher logits, which diminishes updates on low-probability channels and weakens the transfer of inter-class relational information.

We propose a **plug-and-play auxiliary ranking loss based on Kendall's τ coefficient** that can be seamlessly integrated into any logit-based distillation framework. It:

- supplies inter-class relational information that KL divergence under-weights;
- rebalances gradients toward low-probability channels;
- is largely invariant to channel scaling and optimizes an objective aligned with KL divergence, acting as a natural **complement rather than a replacement**.

The core loss lives in [`mdistiller/distillers/rankloss.py`](mdistiller/distillers/rankloss.py) and is plugged into several baselines (`KD`, `DKD`, and the multi-level `KD_ours`).

## Installation

Environments:

- Python 3.8
- PyTorch 1.7.0

```bash
pip3 install -r requirements.txt
python3 setup.py develop
```

## Datasets

- **CIFAR-100** is downloaded automatically to `./data`.
- **ImageNet**: download from <https://image-net.org/> and put it under `./data/imagenet`.

Download the teacher checkpoints `cifar_teachers.tar` from the [mdistiller release](https://github.com/megvii-research/mdistiller/releases/tag/checkpoints) and untar them to `./download_ckpts`:

```bash
tar xvf cifar_teachers.tar -C ./download_ckpts
```

## Training

The ranking loss is controlled by two extra arguments: `--weight` (loss weight, maps to `EXPERIMENT.RK_WEIGHT`) and `--beta` (Kendall's τ soft-sign sharpness, maps to `EXPERIMENT.RK_BETA`).

### CIFAR-100

```bash
python3 tools/train_ours.py --cfg configs/cifar100/same_structure/res32x4_res8x4.yaml
```

### ImageNet

```bash
python3 tools/train_ours.py --cfg configs/imagenet/r34_r18/kd_ours.yaml
```

Batch scripts for sweeping configs are provided in [`train.sh`](train.sh) and [`rk.sh`](rk.sh).

## Plugging the ranking loss into your own distiller

`RankLoss` is model-agnostic — import it and add it to any logit-based objective:

```python
from mdistiller.distillers.rankloss import RankLoss

loss_rk = weight * RankLoss(logits_student, logits_teacher, beta=beta, temprature=temperature)
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{guan2025ranking,
  title     = {Enhancing Logits Distillation with Plug\&Play Kendall's $\tau$ Ranking Loss},
  author    = {Guan, Yuchen and Cheng, Runxi and Liu, Kang and Yuan, Chun},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2025}
}
```

## Acknowledgement

This code is built on [mdistiller](https://github.com/megvii-research/mdistiller). Sincere gratitude to its contributors.

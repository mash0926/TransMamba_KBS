# TransMamba: Time-Frequency Discriminative Feature Learning for Multivariate Time Series Anomaly Detection

This repository contains the **official PyTorch implementation** of TransMamba.

## Introduction

Time series anomaly detection methods that rely solely on reconstruction error for both training and detection face two challenges.

- They may overfit to abnormal noise in the training data, hindering point-wise anomaly detection.
- They may struggle to extract discriminative features for pattern-wise anomaly detection.

We propose **TransMamba**, an unsupervised time-frequency hybrid architecture that combines the complementary strengths of Transformer and Mamba through two parallel modules.

- **Local Variations Perception Module (LVPM)** uses shared patch attention to compare local variation dependencies across temporal resolutions for point-wise anomaly detection.
- **Global Patterns Representation Module (GPRM)** combines full-window spectral modeling with Mamba and multi-granularity contrastive learning for pattern-wise anomaly detection.

| ![TransMamba architecture](pics/TransMamba.png) |
| :---: |
| *Figure 1. The overall architecture of TransMamba.* |

## Main Results

Extensive experiments on five real-world datasets and five synthetic datasets using multiple evaluation metrics validate the effectiveness of TransMamba.

![Table 2. Results on five real-world datasets](pics/table2.png)

![Table 3. Multi-metric results on three real-world datasets and five synthetic datasets](pics/table3.png)

<p align="center"><img src="pics/table11.png" alt="Table 11. Computational efficiency and detection performance" width="600"></p>

| ![Dual-domain anomaly scores](pics/anomaly_score.png) |
| :---: |
| *Figure 2. Time-domain, frequency-domain, and combined anomaly scores for five anomaly types in TODS.* |

## Quick Start

### 1. Environment Setup

- Install **Python 3.10.14**, **PyTorch 2.1.1**, and **CUDA 11.8**.
- Install the dependencies in [requirements.txt](requirements.txt) and `mamba-ssm==1.2.0.post1`.

### 2. Download Data

- Download the datasets from [Google Drive](https://drive.google.com/drive/folders/1vD9AUGznwr3kfTsl8NkgxJQ9KMlfJowz?usp=drive_link) and place them under `./dataset/`.
- For **SWaT**, follow the [official instructions](https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/) to obtain access.

### 3. Training & Evaluation

- We provide experiment scripts for all benchmarks under `./scripts`.\
  You can reproduce the results by running the following commands:

**Real-world datasets**

```bash
bash ./scripts/TransMamba/SMAP.sh
bash ./scripts/TransMamba/MSL.sh
bash ./scripts/TransMamba/PSM.sh
bash ./scripts/TransMamba/SMD.sh
bash ./scripts/TransMamba/SWaT.sh
```

**Synthetic datasets (TODS)**

The five synthetic datasets generated with TODS cover point-wise anomalies (global and contextual) and pattern-wise anomalies (shapelet, seasonal, and trend). Place each dataset in `./dataset/synthetic_datasets/<type>_anomaly/`.

```bash
bash ./scripts/TransMamba/global.sh
bash ./scripts/TransMamba/contextual.sh
bash ./scripts/TransMamba/shapelet.sh
bash ./scripts/TransMamba/seasonal.sh
bash ./scripts/TransMamba/trend.sh
```

## Contact

If you have any questions, please contact [mash@hdu.edu.cn](mailto:mash@hdu.edu.cn).

## Acknowledgement

We thank the authors of [Anomaly Transformer](https://github.com/thuml/Anomaly-Transformer) and [DCdetector](https://github.com/DAMO-DI-ML/KDD2023-DCdetector) for sharing their code.

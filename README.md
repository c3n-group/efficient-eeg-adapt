# Parameter-Efficient Self-Supervised Adaptation for EEG-FM under Fixed Computational Budgets

> **MICCAI 2026**.

**Authors:** Meghal Dani and Stefanie Liebe

## Abstract

EEG foundation models pretrained via self-supervised learning promise transferable
representations, but their generalization remains limited, especially across diverse
clinical datasets. Full fine-tuning is impractical for resource-constrained clinical
settings due to high computational requirements. In this work, we investigate whether
parameter-efficient self-supervised adaptation updating only 9–29% of parameters
suffices to align representations to target tasks. We evaluate our method on two
state-of-the-art models with different pretraining objectives: BIOT (contrastive) and
CBraMod (masked reconstruction), and evaluate on three clinical EEG datasets for
abnormality detection (TUAB), event classification (TUEV), and seizure detection
(CHBMIT) under both in-distribution and out-of-distribution conditions. SSL adaptation
yields consistent gains over linear probing, up to 20× AUCPR. Under a fixed compute
budget, peak performance requires only 20–50% of available unlabeled data. Critically,
when total window count is fixed, performance remains invariant to patient count,
suggesting that performance is dependent on overall temporal window diversity only. Our
findings demonstrate that parameter-efficient adaptation enables effective deployment of
EEG Foundation models (EEG-FM) with minimal computational overhead and data collection
burden.

**Keywords:** EEG · Self-Supervised Learning · Foundation Models

---

## Repository structure

```
.
├── data_preprocessing/        # Convert raw EDF datasets into model-ready segments
│   ├── preprocess_tuab.py
│   ├── preprocess_tuev.py
│   ├── CHB-MIT/{process1.py,process2.py}
│   └── process_data.sh
├── dataset_pretrain/          # Build LMDB stores for self-supervised adaptation (SPT)
│   ├── make_TUEV_for_pretraining.py
│   ├── make_TUAB_for_pretraining.py
│   ├── make_CHBMIT_for_pretraining.py
│   └── pretraining_data_loader.py
└── src/
    ├── main.py                
    ├── trainer.py             
    ├── model_factory.py       # Builds BIOT / CBraMod backbone + classifier head
    ├── refactor_datasets.py   # Dynamic dataset loading
    ├── models/                
    ├── datasets/              
    |── utils/ 
    ├── conf/                  # Hydra configs (model / dataset / method / launchers)
    └── ablation_diversityP/   # Ablation: patient count (P)
        ablation_diversityN/   # Ablation: unlabelled data and repition trade-off            
        ablation_layer/        # Ablation: layers to adapt
```


## 1. Setup

### Environment

The code uses PyTorch (CUDA 12.1 build) with [Weights&Biases](https://wandb.ai/site/) for
experiment monitoring, [Hydra](https://hydra.cc) for configuration and
[submitit](https://github.com/facebookincubator/submitit) for SLURM launching. Use **either**
of the two paths below.

**Conda** (creates the `eegfm_adapt` env with all dependencies, pip packages included):

```bash
conda env create -f environment.yml
conda activate eegfm_adapt
```

**pip** (into an existing Python 3.12 environment) — the `--extra-index-url` is required to
fetch the `+cu121` PyTorch wheels:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

### Download the datasets

Download the three clinical EEG datasets used in the study:

| Dataset | Link |
|---------|------|
| TUEV (event classification) | https://isip.piconepress.com/projects/nedc/data/tuh_eeg/tuh_eeg_events/v2.0.1/|
| TUAB (abnormality detection) | https://isip.piconepress.com/projects/nedc/data/tuh_eeg/tuh_eeg_abnormal/v3.0.1/ |
| CHB-MIT (seizure detection) | https://physionet.org/content/chbmit/1.0.0/ |

### Pretrained foundation-model weights

Obtain the pretrained backbone checkpoints from the original BIOT and CBraMod releases
and place them under your `weights_dir_base` (see configuration below). The expected
filenames (set in `src/conf/model/*.yaml`) are:

- BIOT: `EEG-SHHS+PREST-18-channels.ckpt`
- CBraMod: `cbramod_main_pretrained_weights.pth`

### Configure your paths

1. **`src/conf/config.yaml`** — replace the placeholders:
   ```yaml
   output_dir:       <set your output directory here>   # where logs/checkpoints/predictions are written
   model_dir_base:   <path where model checkpoints are stored>
   weights_dir_base: <path where foundation model pretrained weights are stored>
   ```

2. **Dataset configs** (`src/conf/dataset/*.yaml`). 

### Weights & Biases (optional)

Logging to W&B is enabled by default (`training.wandb: True`). Run `wandb login` to use this feature, or
disable it with `training.wandb=False` in `src/conf/config.yaml`. 

---

## 2. Preprocess the data

Convert the raw EDF downloads into model-ready segments for supervised training. Reset $WORK in each script, then run from the **repository root**:

```bash
# TUEV / TUAB
python data_preprocessing/preprocess_tuev.py
python data_preprocessing/preprocess_tuab.py

# CHB-MIT (two stages)
python data_preprocessing/CHB-MIT/process1.py   # clean raw recordings
python data_preprocessing/CHB-MIT/process2.py   # segment into windows
```

For the self-supervised adaptation stage, build the 30 s LMDB stores:

```bash
python dataset_pretrain/make_TUEV_for_pretraining.py
python dataset_pretrain/make_TUAB_for_pretraining.py
python dataset_pretrain/make_CHBMIT_for_pretraining.py
```
---

## 3. Run experiments

All runs go through `src/main.py` with Hydra. Run from the `src/` directory:

```bash
cd src
```

Each run is defined by four Hydra options: `model`, `dataset`, `method`, and `seed`. Two
foundation models are supported — **BIOT** (`model=biot`) and **CBraMod** (`model=cbramod`) —
across three datasets — **TUAB** (`dataset=tuab`), **TUEV** (`dataset=tuev`), and **CHB-MIT**
(`dataset=chbmit`). The `method` option selects the adaptation strategy: `method=fm_freeze`
is the **linear probe** (backbone frozen, only the classifier is trained), while
`method=step_up` is the **parameter-efficient SSL adaptation** ("Step-Up" pretraining on
unlabeled 30 s windows, followed by probing on the target task).

### Single run

```bash
# Linear probe (fm_freeze), CBraMod on TUEV
python main.py model=cbramod dataset=tuev method=fm_freeze seed=42

# SSL adaptation (step_up), BIOT on TUAB
python main.py model=biot dataset=tuab method=step_up seed=42
```

### Multirun via Hydra (full result matrix)

```bash
# 2 models × 3 datasets × 2 methods × 5 seeds via Hydra multirun
python main.py -m \
    model=cbramod,biot \
    dataset=chbmit,tuev,tuab \
    method=fm_freeze,step_up \
    seed=42,123,2021,3407,8888
```

The five reported seeds are `42, 123, 2021, 3407, 8888`. 

## 4. Ablations

Each ablation has its own entry point, config tree.

```bash
cd src

# Window-count diversity (N): peak performance vs. amount of unlabeled data
python ablation_diversityN/main_diversityN.py -m ...   # same as main experiment

# Patient-count diversity (P): performance vs. number of patients at fixed window count
python ablation_diversityP/main_diversityP.py -m ...   # same as main experiment

# Number of unfrozen layers (parameter budget: 9–29% of parameters)
python ablation_layer/main_layer.py -m ...             # same as main experiment
```




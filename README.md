# Cross-Modality Self-Supervision (CM-SSL) for Unimodal Physiological Signal Representation Learning

![workflow](./poster.png)

## Overview

CM-SSL is a two-stage self-supervised representation learning framework for unimodal physiological signals (ECG or PPG) that leverages synchronized multi-modal ECG–PPG recordings during pre-training while requiring only a single modality at inference time:

1. **Stage 1 — Joint Cross-Modal Vector-Quantized Tokenizer (`JTwBio_Tokenzier`)**: Encodes synchronized ECG–PPG patches into a shared discrete codebook using L2-normalized EMA vector quantization (adapted from [LaBraM](https://github.com/935963004/LaBraM)) with a linear projection into the codebook space and a Transformer reconstruction decoder.
2. **Stage 2 — Unimodal Masked Token Prediction (`JTwBio_Encoder`)**: Freezes the Stage 1 tokenizer (including its projection layer and codebook, with `eval()` mode and EMA updates disabled) and trains a unimodal Transformer encoder to predict the cross-modal discrete tokens from a single modality (ECG or PPG) under configurable masked patch prediction (`mask_ratio`, default `0.5`; set `0.0` for unmasked cross-modal prediction).

---

## Getting Started

### Environment

```bash
git clone https://github.com/ximosss/cm-ssl.git
cd cm-ssl
conda create -n cmssl python=3.11
conda activate cmssl
pip install -r requirements.txt
```

### Datasets & Standardized Preprocessing

**Pre-training Dataset**
- **PulseDB**: Synchronized ECG–PPG recordings sourced from MIMIC-III and VitalDB ([Paper](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2022.1090854/full), [Repo](https://github.com/pulselabteam/PulseDB)).

**Downstream Datasets**
- **PPG**:
  - [UCI Cuff-Less BP](https://springernature.figshare.com/articles/dataset/UCI_dataset/20496258): Systolic & Diastolic Blood Pressure estimation (125 Hz, recording-level split).
  - [BIDMC](https://physionet.org/content/bidmc/1.0.0/): Heart Rate (HR) & Respiratory Rate (RR, in bpm) estimation (125 Hz, subject-level split).
  - [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia): HR & RR (in bpm) estimation across 15 subjects (64 Hz → 125 Hz anti-aliased polyphase resampling, 5-fold subject-level CV supported).
- **ECG**:
  - [CSN](https://physionet.org/content/ecg-arrhythmia/1.0.0/): Multi-label arrhythmia classification (500 Hz → 125 Hz anti-aliased resampling).
  - [PhysioNet 2017](https://physionet.org/content/challenge-2017/1.0.0/): 4-class AF classification (300 Hz → 125 Hz anti-aliased resampling, 10s windowing with recording-level split and recording-level prediction aggregation).
  - [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/): 5-superclass multi-label ECG classification (100 Hz → 125 Hz anti-aliased resampling, official patient-stratified folds 1–8 / 9 / 10).

Run the standardized preprocessing routines in [`src/data_modules/preprocessing.py`](./src/data_modules/preprocessing.py) and [`data_preprocessing.ipynb`](./data_preprocessing.ipynb).

> **Data Leakage & Overlap Note:** PulseDB combines MIMIC-III and VitalDB, whereas BIDMC and UCI Cuff-Less BP derive from MIMIC-II (which shares patients with MIMIC-III). Before pre-training, use `filter_overlapping_mimic_subjects()` in [`src/data_modules/preprocessing.py`](./src/data_modules/preprocessing.py) to exclude known overlapping subject IDs, and pass `subject_ids_npy_file` to `ECGPPGDataModule` for subject-level pre-training splits. Because the public UCI `.mat` distribution omits patient identifiers, recording-level splitting is used and results on non-MIMIC cohorts (e.g., PPG-DaLiA 5-fold CV) should be evaluated alongside UCI.

---

## Usage

### 1. Stage 1 — Pre-train Joint Tokenizer
```bash
python3 -m src.app.run_jtwbio_tokenizer_pretraining --config src/configs/jtwbio_tokenizer_config.yaml
```

### 2. Stage 2 — Pre-train Unimodal Encoder
```bash
python3 -m src.app.run_jtwbio_encoder_pretraining fit --config src/configs/jtwbio_encoder_config.yaml
```
Capacity tiers can be configured directly in `src/configs/jtwbio_encoder_config.yaml`:
- **Small** (`E_embed=256, E_nhead=8, E_num_layers=6`, ~5M params — matched to 1D ResNet baselines)
- **Base** (`E_embed=384, E_nhead=6, E_num_layers=12`, ~22M params — matched to MoCo-v3 ViT-Small)
- **Large** (`E_embed=1024, E_nhead=16, E_num_layers=12`, ~152M params)

### 3. Downstream Fine-Tuning (Unified Fair-Comparison Protocol)

All models (CM-SSL and all 7 baselines: SimCLR, BYOL, SimSiam, TFC, MoCo-v3, PaPaGei, HeartLang) share the unified fine-tuning engine in [`src/utils/core.py`](./src/utils/core.py) and aligned hyperparameters in [`conf/config.yaml`](./conf/config.yaml) / [`conf/jtwbio_encoder_finetuning.yaml`](./conf/jtwbio_encoder_finetuning.yaml):
- **Normalization**: Per-segment z-score along the time axis (`normalization: "per_sample"`), preserving waveform morphology and matching PaPaGei's protocol.
- **Head & Loss**: Standardized 2-layer MLP (`head_type: "mlp"`, or `"linear"` for linear probing) and consistent regression loss (`regression_loss: "l1"` or `"mse"`).
- **Model Selection**: `BalancedAccuracy` for multi-class, macro `AUROC` for multi-label, and `MAE` for regression; best checkpoint synced across all DDP ranks and evaluated on an unpadded test loader to eliminate distributed sampler duplication bias.
- **Multi-Seed Evaluation**: Supports multiple seeds via `-s "41 42 43"` in `./run_finetuning.sh` and logs `seed` and `num_params` to `outputs/finetune_summary.csv`.

Single run:
```bash
torchrun --nproc_per_node=2 --rdzv_endpoint=localhost:29500 \
  -m src.modules.encoder_finetuning model=encoder experiment=bidmc_hr data.split_seed=42
```

Batch / multi-seed launcher:
```bash
./run_finetuning.sh \
  -m "encoder simclr byol simsiam tfc mocov3 papagei" \
  -e "ppg_dalia_hr ppg_dalia_rr bidmc_hr bidmc_rr uci_sbp uci_dbp" \
  -s "41 42 43" \
  -g "0,1"
```

### 4. Verification Tests
```bash
pytest -v tests/
```

---

## Acknowledgements

This repository builds upon and adapts components from several open-source works:
- **LaBraM** (ICLR 2024): `NormEMAVectorQuantizer` ([`src/modules/vector_quantization.py`](./src/modules/vector_quantization.py)) and layer-wise LR decay utilities ([`src/utils/optim.py`](./src/utils/optim.py)) — [935963004/LaBraM](https://github.com/935963004/LaBraM).
- **PaPaGei**: `ResNet1DMoE` and PPG utilities ([`baselines/PaPaGei/`](./baselines/PaPaGei)) — Nokia Bell Labs (BSD-3-Clause-Clear).
- **HeartLang**: `ST_ECGFormer` and `QRSTokenizer` ([`baselines/HeartLang/`](./baselines/HeartLang)).
- **ResNet1D**: 1D ResNet backbone ([`src/utils/resnet1d.py`](./src/utils/resnet1d.py)) — Shenda Hong.
- **BYOL / SimCLR / SimSiam / MoCo-v3 / TFC**: Baseline SSL implementations adapted from their official repositories.

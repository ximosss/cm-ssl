import os
import tempfile
import numpy as np
import pytest
import torch
import torch.nn as nn
import lightning as L
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.modules.jtwbio_tokenizer import JTwBio_Tokenzier
from src.modules.jtwbio_encoder import Decoderremoved_Tokenzier, Encoder, JTwBio_Encoder
from src.data_modules.jtwbio_datamodule import ECGPPGDataModule
from src.data_modules.preprocessing import (
    estimate_respiration_rate_bpm,
    extract_uci_bp_windows,
    filter_overlapping_mimic_subjects,
    preprocess_physionet2017_records,
    resample_signal,
    subject_level_kfold,
)
from src.utils.core import (
    StandardSignalDataset,
    build_prediction_head,
    normalize_features,
    run_finetuning_pipeline,
)
from baselines.HeartLang.modeling_pretrain import ST_ECGFormer
from baselines.HeartLang.run_heartlang_finetuning import HeartLangFineTuningModel


def _make_small_tokenizer(d_embed=32, q_dim=16):
    return JTwBio_Tokenzier(
        D_embed=d_embed,
        num_patches=4,
        patch_size=16,
        max_seq_length=64,
        num_encoder_transformer_heads=4,
        num_decoder_transformer_heads=4,
        num_transformer_encoder_layers=2,
        num_transformer_decoder_layers=1,
        quantizer_num_embeddings=32,
        quantizer_embedding_dim=q_dim,
        quantizer_commitment_beta=0.25,
        quantizer_kmeans_init=False,
        used_channel=[0, 1],
        ecg_weight=1.0,
        ppg_weight=1.0,
        learning_rate=1e-3,
        warmup_epochs=1,
        total_epochs=4,
    )


@pytest.mark.parametrize("d_embed,q_dim", [(32, 32), (32, 16)])
def test_stage1_to_stage2_proj_strict_loading_and_token_match(tmp_path, d_embed, q_dim):
    """Verify Stage 2 retains self.proj, strictly loads Stage 1 weights, and yields identical tokens."""
    torch.manual_seed(0)
    tok = _make_small_tokenizer(d_embed=d_embed, q_dim=q_dim)
    tok.eval()

    ckpt_path = tmp_path / "stage1.ckpt"
    torch.save({"state_dict": tok.state_dict()}, ckpt_path)

    enc = JTwBio_Encoder(
        E_in_dim=16,
        E_embed=32,
        E_nhead=4,
        E_drop_rate=0.1,
        E_num_layers=2,
        D_embed=d_embed,
        num_patches=4,
        patch_size=16,
        max_seq_length=64,
        num_transformer_heads=4,
        num_transformer_encoder_layers=2,
        quantizer_num_embeddings=32,
        quantizer_embedding_dim=q_dim,
        quantizer_commitment_beta=0.25,
        tokenizer_path=str(ckpt_path),
        tokenizer_used_channel=[0, 1],
        encoder_input_channel=1,
        mask_ratio=0.5,
    )

    assert hasattr(enc.tokenizer, "proj")
    assert torch.allclose(tok.proj.weight, enc.tokenizer.proj.weight)
    assert torch.allclose(tok.proj.bias, enc.tokenizer.proj.bias)

    x = torch.randn(3, 4, 2, 16)
    with torch.no_grad():
        _, _, idx_stage1 = tok(x)
        _, _, idx_stage2 = enc.tokenizer(x)
    assert torch.equal(idx_stage1, idx_stage2)

    # Corrupt checkpoint missing proj.weight must raise RuntimeError (no silent drop!)
    broken_sd = {k: v for k, v in tok.state_dict().items() if not k.startswith("proj.")}
    broken_ckpt = tmp_path / "broken.ckpt"
    torch.save({"state_dict": broken_sd}, broken_ckpt)
    with pytest.raises(RuntimeError, match="proj.weight"):
        enc.tokenizer.load_stage1_weights(str(broken_ckpt))


def test_stage2_tokenizer_stays_frozen_during_train_mode():
    """Calling model.train() must NEVER re-enable tokenizer dropout or EMA codebook updates."""
    torch.manual_seed(1)
    enc = JTwBio_Encoder(
        E_in_dim=16,
        E_embed=32,
        E_nhead=4,
        E_drop_rate=0.1,
        E_num_layers=2,
        D_embed=32,
        num_patches=4,
        patch_size=16,
        max_seq_length=64,
        num_transformer_heads=4,
        num_transformer_encoder_layers=2,
        quantizer_num_embeddings=32,
        quantizer_embedding_dim=32,
        quantizer_commitment_beta=0.25,
        tokenizer_path="",
        mask_ratio=0.5,
    )

    enc.train()
    assert enc.tokenizer.training is False
    assert enc.tokenizer.quantizer.embedding.update is False
    assert all(not p.requires_grad for p in enc.tokenizer.parameters())

    codebook_before = enc.tokenizer.quantizer.embedding.weight.clone()
    x = torch.randn(4, 4, 2, 16)

    # Target indices must be identical across repeated calls even while enc is in train() mode
    idx_a, _ = enc(x)
    idx_b, _ = enc(x)
    assert torch.equal(idx_a, idx_b)

    # After backward + optimizer step, codebook must remain bit-for-bit identical
    opt = torch.optim.AdamW([p for p in enc.parameters() if p.requires_grad], lr=1e-3)
    loss, _ = enc._compute_loss_and_acc(x)
    loss.backward()
    opt.step()

    assert enc.mask_token.grad is not None if hasattr(enc, "mask_token") else enc.encoder.mask_token.grad is not None
    assert torch.equal(codebook_before, enc.tokenizer.quantizer.embedding.weight)


def test_encoder_stochastic_depth_preserves_residual():
    """StochasticDepth must skip only the residual delta, never zero out the entire hidden tensor."""
    torch.manual_seed(2)
    encoder = Encoder(
        in_dim=16,
        E_embed=32,
        max_seq_length=64,
        nhead=4,
        drop_rate=0.0,
        num_layers=2,
        stochastic_depth_prob=0.99,
    )
    encoder.train()
    x = torch.randn(8, 4, 16)
    out = encoder(x)
    # No sample row should be completely zeroed out
    row_norms = out.abs().sum(dim=(1, 2))
    assert (row_norms > 0).all()


def test_stage1_and_stage2_lightning_schedulers_and_codebook_usage(tmp_path):
    """Verify Stage 1 LLRD + scheduler stepping, no /100 bug, and Stage 2 max_steps=-1 fix."""
    torch.manual_seed(3)
    raw_np = np.random.randn(24, 2, 64).astype(np.float32) * 5.0
    subject_ids = np.repeat(np.arange(6), 4)
    data_path = tmp_path / "pulsedb_synth.npy"
    subj_path = tmp_path / "subject_ids.npy"
    np.save(data_path, raw_np)
    np.save(subj_path, subject_ids)

    dm = ECGPPGDataModule(
        train_npy_file=str(data_path),
        subject_ids_npy_file=str(subj_path),
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        model_input_num_patches_Nt=4,
        model_input_patch_size_t=16,
        stride_for_sequences_raw=64,
        split_from_train_ratios=[0.6, 0.2, 0.2],
        seed=42,
    )
    dm.setup("fit")
    assert len(dm.dataset_train) > 0 and len(dm.dataset_val) > 0 and len(dm.dataset_test) > 0

    tok = _make_small_tokenizer(d_embed=32, q_dim=32)
    trainer1 = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer1.fit(tok, datamodule=dm)

    # Layer-wise LR decay must assign distinct learning rates across groups
    opt1 = trainer1.optimizers[0]
    group_lrs = [g["lr"] for g in opt1.param_groups]
    assert max(group_lrs) > min(group_lrs)
    # Cosine scheduler must have stepped away from initial warmup LR
    assert trainer1.lr_scheduler_configs[0].scheduler.last_epoch > 0

    # Codebook usage must NOT divide input by 100
    tok.eval()
    val_loader = dm.val_dataloader()
    counts = tok.calculate_current_codebook_usage(val_loader, distributed=False)
    expected_counts = torch.zeros(32, dtype=torch.long)
    with torch.no_grad():
        for batch in val_loader:
            _, _, idx = tok(batch.float())
            expected_counts += torch.bincount(idx.view(-1), minlength=32)
    assert torch.equal(counts, expected_counts)

    # Stage 2 Lightning smoke test (catches max_steps=-1 bug)
    ckpt_path = tmp_path / "tok.ckpt"
    torch.save({"state_dict": tok.state_dict()}, ckpt_path)
    enc = JTwBio_Encoder(
        E_in_dim=16,
        E_embed=32,
        E_nhead=4,
        E_drop_rate=0.1,
        E_num_layers=2,
        D_embed=32,
        num_patches=4,
        patch_size=16,
        max_seq_length=64,
        num_transformer_heads=4,
        num_transformer_encoder_layers=2,
        quantizer_num_embeddings=32,
        quantizer_embedding_dim=32,
        quantizer_commitment_beta=0.25,
        tokenizer_path=str(ckpt_path),
        learning_rate=1e-3,
        mask_ratio=0.5,
    )
    trainer2 = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer2.fit(enc, datamodule=dm)
    assert trainer2.lr_scheduler_configs[0].scheduler.last_epoch > 0
    assert torch.equal(tok.quantizer.embedding.weight, enc.tokenizer.quantizer.embedding.weight)


def test_heartlang_keyword_arguments_fix():
    """Verify HeartLang passes in_chans/in_times by keyword (not into mask_bool_matrix)."""
    torch.manual_seed(4)
    backbone = ST_ECGFormer(
        seq_len=16,
        time_window=8,
        depth=2,
        embed_dim=32,
        heads=4,
        mlp_dim=64,
        dropout=0.0,
        emb_dropout=0.0,
    )
    backbone.eval()
    model = HeartLangFineTuningModel(backbone=backbone, feature_dim=32, num_outputs=5, head_type="mlp")
    model.eval()

    sentence = torch.randn(2, 16, 8)
    in_chans = torch.randint(1, 13, (2, 16))
    in_times = torch.randint(1, 11, (2, 16))

    with torch.no_grad():
        out = model(sentence, in_chans, in_times)
        expected_cls = backbone(
            sentence,
            mask_bool_matrix=None,
            in_chan_matrix=in_chans,
            in_time_matrix=in_times,
            return_all_tokens=True,
        )[:, 0]
        expected_out = model.head(expected_cls)
        broken_cls = backbone(sentence, in_chans, in_times, return_all_tokens=True)[:, 0]

    assert torch.allclose(out, expected_out)
    assert not torch.allclose(expected_cls, broken_cls)


@pytest.mark.parametrize("task_type,num_outputs", [
    ("classification", 4),
    ("multi-label classification", 5),
    ("regression", 1),
])
def test_unified_finetuning_pipeline_saves_best_model_all_tasks(tmp_path, monkeypatch, task_type, num_outputs):
    """Verify classification, multi-label (previously broken +inf!), and regression all save best model."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(5)

    n_train, n_val, n_test, seq_len = 16, 8, 9, 64
    X_tr = torch.randn(n_train, 1, seq_len)
    X_va = torch.randn(n_val, 1, seq_len)
    X_te = torch.randn(n_test, 1, seq_len)

    if task_type == "classification":
        y_tr = torch.arange(n_train) % num_outputs
        y_va = torch.arange(n_val) % num_outputs
        y_te = torch.arange(n_test) % num_outputs
        label_mean, label_std = None, None
        test_rids = np.array(["r0", "r0", "r1", "r1", "r2", "r2", "r3", "r3", "r3"])
        # Ensure each record has consistent label
        y_te = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 3], dtype=torch.long)
    elif task_type == "multi-label classification":
        y_tr = torch.randint(0, 2, (n_train, num_outputs)).long()
        y_va = torch.randint(0, 2, (n_val, num_outputs)).long()
        y_va[0] = 1
        y_va[1] = 0
        y_te = torch.randint(0, 2, (n_test, num_outputs)).long()
        y_te[0] = 1
        y_te[1] = 0
        label_mean, label_std = None, None
        test_rids = None
    else:
        y_tr = torch.randn(n_train)
        y_va = torch.randn(n_val)
        y_te = torch.randn(n_test)
        label_mean = torch.tensor([70.0])
        label_std = torch.tensor([10.0])
        test_rids = None

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.head = build_prediction_head(16, num_outputs, head_type="mlp")

        def forward(self, x):
            return self.head(self.backbone(x))

    cfg = OmegaConf.create({
        "model": {"name": "tiny_test"},
        "experiment": {
            "name": f"synth_{task_type}",
            "type": task_type,
            "num_outputs": num_outputs,
            "prediction_output_path": "test_predictions.npz",
        },
        "data": {"batch_size": 4, "num_workers": 0, "split_seed": 42},
        "training": {
            "finetune_mode": "full_finetuning",
            "regression_loss": "l1",
            "epochs": 3,
            "optimizer": {"lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": 1e-4},
            "scheduler": {"type": "cosine"},
            "early_stopping": {"patience": 5},
        },
        "results": {"summary_file_path": str(tmp_path / "summary.csv")},
    })

    metrics = run_finetuning_pipeline(
        cfg=cfg,
        model=TinyModel(),
        train_dataset=StandardSignalDataset(X_tr, y_tr, target_length=seq_len),
        val_dataset=StandardSignalDataset(X_va, y_va, target_length=seq_len),
        test_dataset=StandardSignalDataset(X_te, y_te, target_length=seq_len),
        rank=0,
        local_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        label_mean=label_mean,
        label_std=label_std,
        test_record_ids=test_rids,
    )

    assert (tmp_path / "checkpoints" / "best_finetuned_model.pth").is_file()
    assert (tmp_path / "summary.csv").is_file()
    saved = np.load(tmp_path / "test_predictions.npz")
    expected_n = 4 if test_rids is not None else n_test
    assert saved["predictions"].shape[0] == expected_n
    assert metrics is not None


def test_normalization_and_preprocessing_utilities():
    # Per-sample normalization along dim=-1
    x_tr = torch.tensor([[10.0, 20.0, 30.0, 40.0], [100.0, 200.0, 300.0, 400.0]])
    n_tr, _, _ = normalize_features(x_tr, x_tr, x_tr, mode="per_sample")
    assert torch.allclose(n_tr.mean(dim=-1), torch.zeros(2), atol=1e-5)
    assert torch.allclose(n_tr.std(dim=-1), torch.ones(2), atol=1e-5)

    # Anti-aliased resampling preserves 10 Hz sinusoid from 300 Hz -> 125 Hz
    t = np.arange(0, 10.0, 1.0 / 300.0)
    sig_300 = np.sin(2 * np.pi * 10.0 * t)
    sig_125 = resample_signal(sig_300, fs_orig=300.0, fs_target=125.0)
    assert len(sig_125) == 1250
    freqs = np.fft.rfftfreq(len(sig_125), d=1.0 / 125.0)
    peak_hz = freqs[np.argmax(np.abs(np.fft.rfft(sig_125)))]
    assert abs(peak_hz - 10.0) < 0.2

    # PhysioNet2017 preprocessing: 300 Hz -> 125 Hz, 10s windows, disjoint record IDs
    rng = np.random.default_rng(0)
    signals = [rng.standard_normal((1, 300 * 15)).astype(np.float32) for _ in range(40)]
    labels = [i % 4 for i in range(40)]
    rids = [f"A{i:04d}" for i in range(40)]
    split = preprocess_physionet2017_records(signals, labels, rids, fs_orig=300.0, fs_target=125.0)
    assert split["train"][0].shape[1:] == (1, 1250)
    assert set(split["train"][2]).isdisjoint(set(split["test"][2]))
    assert set(split["val"][2]).isdisjoint(set(split["test"][2]))

    # UCI BP extraction
    abp = 90.0 + 30.0 * np.sin(2 * np.pi * 1.2 * np.arange(2500) / 125.0)  # SBP=120, DBP=60
    ppg = np.sin(2 * np.pi * 1.2 * np.arange(2500) / 125.0)
    ecg = np.cos(2 * np.pi * 1.2 * np.arange(2500) / 125.0)
    uci_records = [np.stack([ppg, abp, ecg], axis=0) for _ in range(5)]
    uci_grouped = extract_uci_bp_windows(uci_records, window_sec=10.0, stride_sec=10.0)
    assert len(uci_grouped) == 5
    assert uci_grouped["rec_00000"]["features"].shape == (2, 1250)
    assert uci_grouped["rec_00000"]["labels"].shape == (2, 2)

    # 5-fold subject-level CV (e.g., PPG-DaLiA 15 subjects)
    subj_data = {
        f"S{i}": {"features": np.zeros((4, 1250), dtype=np.float32), "labels": np.zeros(4, dtype=np.float32)}
        for i in range(1, 16)
    }
    folds = subject_level_kfold(subj_data, n_folds=5, seed=42)
    assert len(folds) == 5
    all_test_subjs = set()
    for f in folds:
        tr, va, te = set(f["split_ids"]["train"]), set(f["split_ids"]["val"]), set(f["split_ids"]["test"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        all_test_subjs |= te
    assert len(all_test_subjs) == 15

    # MIMIC subject deduplication
    data = np.zeros((5, 2, 1250))
    ids = ["p1", "p2", "p3", "p4", "p2"]
    clean_data, clean_ids, removed = filter_overlapping_mimic_subjects(data, ids, ["p2", "p4"])
    assert removed == 3
    assert list(clean_ids) == ["p1", "p3"]

    # RR estimation returns bpm (not Hz)
    t_resp = np.arange(0, 10.0, 1.0 / 100.0)
    resp = np.sin(2 * np.pi * 0.25 * t_resp)  # 0.25 Hz = 15 bpm
    rr_bpm = estimate_respiration_rate_bpm(resp, fs=100.0)
    assert abs(rr_bpm - 15.0) < 3.0


def test_fair_hyperparameter_alignment_between_cmssl_and_baselines():
    """Ensure CM-SSL and baseline fine-tuning configs use identical training protocols."""
    base_cfg = OmegaConf.load("conf/config.yaml")
    cmssl_cfg = OmegaConf.load("conf/jtwbio_encoder_finetuning.yaml")

    assert base_cfg.data.batch_size == cmssl_cfg.data.batch_size
    assert base_cfg.data.normalization == cmssl_cfg.data.normalization == "per_sample"
    assert base_cfg.training.epochs == cmssl_cfg.training.epochs
    assert base_cfg.training.optimizer == cmssl_cfg.training.optimizer
    assert base_cfg.training.early_stopping.patience == cmssl_cfg.training.early_stopping.patience
    assert base_cfg.training.regression_loss == cmssl_cfg.training.regression_loss
    assert base_cfg.training.head_type == cmssl_cfg.training.head_type

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import hydra
from omegaconf import DictConfig

from .jtwbio_encoder import JTwBio_Encoder
from ..utils.core import (
    build_prediction_head,
    cleanup,
    load_standard_splits,
    run_finetuning_pipeline,
    set_seed,
    setup,
)

log = logging.getLogger(__name__)


class FineTuneDataset(Dataset):
    def __init__(self, data, labels, num_patches, patch_size, target_channels: int = 1, lead_index: int = 1):
        self.data = data
        self.labels = labels
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.target_length = num_patches * patch_size
        self.target_channels = target_channels
        self.lead_index = lead_index

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].clone().detach().float()
        y = self.labels[idx].clone().detach()

        if x.ndim == 1:
            x = x.unsqueeze(0)

        if x.shape[0] == 12 and self.target_channels == 1:
            x = x[self.lead_index, :].unsqueeze(0)

        current_length = x.shape[-1]
        if current_length != self.target_length:
            x = F.interpolate(
                x.unsqueeze(0),
                size=self.target_length,
                mode='linear',
                align_corners=False,
            ).squeeze(0)

        x_patched = x.reshape(self.num_patches, self.patch_size)
        return x_patched, y


class FineTuningModel(nn.Module):
    def __init__(self, backbone, feature_dim, num_outputs, head_type: str = "mlp", head_dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.pooling = nn.AdaptiveAvgPool1d(1)
        self.head = build_prediction_head(
            feature_dim=feature_dim,
            num_outputs=num_outputs,
            head_type=head_type,
            dropout=head_dropout,
        )

    def forward(self, x):
        # x shape: (B, n_t, patch_size)
        features_seq = self.backbone(x)
        features_seq_permuted = features_seq.permute(0, 2, 1)  # (B, E_embed, n_t)
        pooled_features = self.pooling(features_seq_permuted).squeeze(-1)  # (B, E_embed)
        return self.head(pooled_features)


@hydra.main(config_path='../../conf', config_name='jtwbio_encoder_finetuning', version_base=None)
def main(cfg: DictConfig):
    rank, local_rank, world_size, device = setup()
    set_seed(cfg.data.split_seed, rank)

    (
        train_features,
        train_labels,
        val_features,
        val_labels,
        test_features,
        test_labels,
        label_mean,
        label_std,
        test_record_ids,
    ) = load_standard_splits(cfg)

    num_patches = cfg.data.get('num_patches', 10)
    patch_size = cfg.data.get('patch_size', 125)
    lead_index = cfg.data.get('lead_index', 1)

    train_dataset = FineTuneDataset(
        data=train_features,
        labels=train_labels,
        num_patches=num_patches,
        patch_size=patch_size,
        target_channels=cfg.model.in_channels,
        lead_index=lead_index,
    )
    val_dataset = FineTuneDataset(
        data=val_features,
        labels=val_labels,
        num_patches=num_patches,
        patch_size=patch_size,
        target_channels=cfg.model.in_channels,
        lead_index=lead_index,
    )
    test_dataset = FineTuneDataset(
        data=test_features,
        labels=test_labels,
        num_patches=num_patches,
        patch_size=patch_size,
        target_channels=cfg.model.in_channels,
        lead_index=lead_index,
    )

    if rank == 0:
        log.info(f"Loading pretrained CM-SSL encoder from: {cfg.model.pretrained_model_path}")

    # Pass tokenizer_path='' so loading a Stage 2 checkpoint does not require the Stage 1 file on disk.
    jtwbio_model = JTwBio_Encoder.load_from_checkpoint(
        cfg.model.pretrained_model_path,
        map_location='cpu',
        tokenizer_path='',
        strict=False,
    )
    backbone = jtwbio_model.encoder
    feature_dim = jtwbio_model.hparams.E_embed

    model = FineTuningModel(
        backbone=backbone,
        feature_dim=feature_dim,
        num_outputs=cfg.experiment.num_outputs,
        head_type=cfg.training.get('head_type', 'mlp'),
        head_dropout=cfg.training.get('head_dropout', 0.0),
    )

    try:
        run_finetuning_pipeline(
            cfg=cfg,
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=device,
            label_mean=label_mean,
            label_std=label_std,
            test_record_ids=test_record_ids,
        )
    finally:
        cleanup()


if __name__ == "__main__":
    main()

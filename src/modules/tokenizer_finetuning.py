import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from einops import rearrange
import hydra
from omegaconf import DictConfig

from .jtwbio_encoder import Decoderremoved_Tokenzier
from ..utils.core import (
    build_prediction_head,
    cleanup,
    load_standard_splits,
    run_finetuning_pipeline,
    set_seed,
    setup,
)

log = logging.getLogger(__name__)


class TokenizerFineTuneDataset(Dataset):
    def __init__(self, data, labels, num_patches=10, patch_size=125, modality_channel: int = 1, lead_index: int = 1):
        self.data = data
        self.labels = labels
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.target_length = num_patches * patch_size
        self.modality_channel = modality_channel
        self.lead_index = lead_index

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].clone().detach().float()
        y = self.labels[idx].clone().detach()

        if x.ndim == 1:
            x = x.unsqueeze(0)
        elif x.shape[0] == 12:
            x = x[self.lead_index, :].unsqueeze(0)
        elif x.shape[0] == 2:
            x = x[self.modality_channel, :].unsqueeze(0)

        if x.shape[-1] != self.target_length:
            x = F.interpolate(
                x.unsqueeze(0),
                size=self.target_length,
                mode='linear',
                align_corners=False,
            ).squeeze(0)

        padding = torch.zeros_like(x)
        if self.modality_channel == 0:
            x = torch.cat([x, padding], dim=0)
        else:
            x = torch.cat([padding, x], dim=0)
        x = rearrange(x, 'c (n_t t) -> n_t c t', n_t=self.num_patches, t=self.patch_size)
        return x, y


class TokenizerFineTuningModel(nn.Module):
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
        features_seq, _, _ = self.backbone(x)
        features_seq_permuted = features_seq.permute(0, 2, 1)
        pooled_features = self.pooling(features_seq_permuted).squeeze(-1)
        return self.head(pooled_features)


@hydra.main(config_path='../../conf', config_name='config', version_base=None)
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

    num_patches = cfg.model.get('num_patches', 10)
    patch_size = cfg.model.get('patch_size', 125)
    modality_channel = cfg.model.get('modality_channel', 1)

    train_dataset = TokenizerFineTuneDataset(
        train_features, train_labels, num_patches=num_patches, patch_size=patch_size, modality_channel=modality_channel
    )
    val_dataset = TokenizerFineTuneDataset(
        val_features, val_labels, num_patches=num_patches, patch_size=patch_size, modality_channel=modality_channel
    )
    test_dataset = TokenizerFineTuneDataset(
        test_features, test_labels, num_patches=num_patches, patch_size=patch_size, modality_channel=modality_channel
    )

    detokenizer = Decoderremoved_Tokenzier(
        D_embed=cfg.model.D_embed,
        num_patches=num_patches,
        patch_size=patch_size,
        max_seq_length=cfg.model.max_seq_length,
        num_transformer_heads=cfg.model.num_transformer_heads,
        num_transformer_encoder_layers=cfg.model.num_transformer_encoder_layers,
        quantizer_num_embeddings=cfg.model.quantizer_num_embeddings,
        quantizer_embedding_dim=cfg.model.quantizer_embedding_dim,
        quantizer_commitment_beta=cfg.model.quantizer_commitment_beta,
        quantizer_kmeans_init=cfg.model.get('quantizer_kmeans_init', False),
        quantizer_codebook_init_path=cfg.model.get('quantizer_codebook_init_path', ''),
        used_channel=list(cfg.model.get('used_channel', [0, 1])),
    )
    detokenizer.load_stage1_weights(cfg.model.pretrained_model_path)
    detokenizer.quantizer.embedding.update = False

    feature_dim = cfg.model.quantizer_embedding_dim
    model = TokenizerFineTuningModel(
        backbone=detokenizer,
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

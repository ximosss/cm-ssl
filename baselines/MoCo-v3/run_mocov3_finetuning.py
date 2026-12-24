import logging
import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig

from .mocov3_pretraining import MoCo_ViT_TS, vit_1d
from baselines.SimCLR.run_simclr_finetuning import FineTuningModel
from src.utils.core import (
    StandardSignalDataset as FineTuneDataset,
    cleanup,
    load_standard_splits,
    run_finetuning_pipeline,
    set_seed,
    setup,
)

log = logging.getLogger(__name__)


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

    lead_index = cfg.data.get('lead_index', 1)
    train_dataset = FineTuneDataset(
        train_features, train_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels, lead_index=lead_index
    )
    val_dataset = FineTuneDataset(
        val_features, val_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels, lead_index=lead_index
    )
    test_dataset = FineTuneDataset(
        test_features, test_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels, lead_index=lead_index
    )

    full_moco_model = MoCo_ViT_TS(
        vit_backbone=lambda num_classes: vit_1d(
            seq_len=cfg.model.seq_len,
            in_chans=cfg.model.in_channels,
            patch_size=cfg.model.vit.patch_size,
            embed_dim=cfg.model.vit.embed_dim,
            depth=cfg.model.vit.depth,
            num_heads=cfg.model.vit.num_heads,
            mlp_ratio=cfg.model.vit.mlp_ratio,
            num_classes=num_classes,
        ),
        dim=cfg.model.moco.dim,
        mlp_dim=cfg.model.moco.mlp_dim,
        T=cfg.model.moco.T,
    )

    if rank == 0:
        log.info(f"Loading pretrained MoCo v3 weights from: {cfg.model.pretrained_model_path}")
    pretrained_dict = torch.load(cfg.model.pretrained_model_path, map_location='cpu', weights_only=False)
    full_moco_model.load_state_dict(pretrained_dict, strict=False)

    backbone = full_moco_model.base_encoder
    feature_dim = backbone.embed_dim
    backbone.head = nn.Identity()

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

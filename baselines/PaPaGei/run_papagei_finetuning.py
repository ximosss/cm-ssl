import logging
import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig

from baselines.PaPaGei.resnet import ResNet1DMoE
from baselines.PaPaGei.utils import load_model_without_module_prefix
from src.utils.core import (
    StandardSignalDataset as FineTuneDataset,
    build_prediction_head,
    cleanup,
    load_standard_splits,
    run_finetuning_pipeline,
    set_seed,
    setup,
)

log = logging.getLogger(__name__)


class PaPaGeiFineTuningModel(nn.Module):
    def __init__(self, backbone, feature_dim, num_outputs, head_type: str = "mlp", head_dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.head = build_prediction_head(
            feature_dim=feature_dim,
            num_outputs=num_outputs,
            head_type=head_type,
            dropout=head_dropout,
        )

    def forward(self, x):
        outputs = self.backbone(x)
        # ResNet1DMoE returns (out_class, out_moe1, out_moe2, out_pooled);
        # PaPaGei-S uses outputs[0] (512-d projection) as its standard representation.
        features = outputs[0] if isinstance(outputs, tuple) else outputs
        return self.head(features)


@hydra.main(config_path='../../conf', config_name='config', version_base=None)
def main(cfg: DictConfig):
    rank, local_rank, world_size, device = setup()
    set_seed(cfg.data.split_seed, rank)

    # Note: load_standard_splits uses per_sample z-score normalization by default,
    # matching PaPaGei's official per-segment normalization protocol (125 Hz, 10s = 1250 samples).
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

    train_dataset = FineTuneDataset(
        train_features, train_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels
    )
    val_dataset = FineTuneDataset(
        val_features, val_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels
    )
    test_dataset = FineTuneDataset(
        test_features, test_labels, target_length=cfg.data.target_signal_length, target_channels=cfg.model.in_channels
    )

    backbone = ResNet1DMoE(
        in_channels=cfg.model.in_channels,
        base_filters=cfg.model.base_filters,
        kernel_size=cfg.model.kernel_size,
        stride=cfg.model.stride,
        groups=cfg.model.groups,
        n_block=cfg.model.n_block,
        n_classes=cfg.model.n_classes,
        n_experts=cfg.model.n_experts,
    )

    if rank == 0:
        log.info(f"Loading pretrained PaPaGei weights from: {cfg.model.pretrained_model_path}")
    backbone = load_model_without_module_prefix(backbone, cfg.model.pretrained_model_path)

    model = PaPaGeiFineTuningModel(
        backbone=backbone,
        feature_dim=cfg.model.n_classes,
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

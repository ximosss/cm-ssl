import logging
import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig

from baselines.BYOL.byol_pretraining import BYOL
from baselines.SimCLR.Resnet1d import ResNet1D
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

    byol_backbone = ResNet1D(
        in_channels=cfg.model.in_channels,
        base_filters=cfg.model.base_filters,
        kernel_size=cfg.model.kernel_size,
        stride=cfg.model.stride,
        groups=cfg.model.groups,
        n_block=cfg.model.n_block,
        n_classes=cfg.model.hidden_dim,
        use_do=cfg.model.get('use_do', False),
    )

    byol_model_to_load = BYOL(
        net=byol_backbone,
        hidden_layer=-1,
        projection_size=cfg.model.projection_dim,
        projection_hidden_size=4096,
        moving_average_decay=0.99,
        sync_batchnorm=False,
    )

    if rank == 0:
        log.info(f"Loading pretrained BYOL weights from: {cfg.model.pretrained_model_path}")
    pretrained_dict = torch.load(cfg.model.pretrained_model_path, map_location='cpu', weights_only=False)
    byol_model_to_load.load_state_dict(pretrained_dict, strict=False)

    backbone = byol_model_to_load.online_encoder.net
    feature_dim = backbone.final_bn.num_features
    backbone.dense = nn.Identity()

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

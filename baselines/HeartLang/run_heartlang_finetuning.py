import logging
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import hydra
from omegaconf import DictConfig

from .modeling_pretrain import ST_ECGFormer
from src.utils.core import (
    build_prediction_head,
    cleanup,
    run_finetuning_pipeline,
    set_seed,
    setup,
)

log = logging.getLogger(__name__)


class HeartLangFineTuneDataset(Dataset):
    def __init__(self, sentences, in_chans, in_times, labels):
        self.sentences = sentences
        self.in_chans = in_chans
        self.in_times = in_times
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.sentences[idx].clone().detach().float(),
            self.in_chans[idx].clone().detach().long(),
            self.in_times[idx].clone().detach().long(),
            self.labels[idx].clone().detach(),
        )


class HeartLangFineTuningModel(nn.Module):
    def __init__(self, backbone, feature_dim, num_outputs, head_type: str = "mlp", head_dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.head = build_prediction_head(
            feature_dim=feature_dim,
            num_outputs=num_outputs,
            head_type=head_type,
            dropout=head_dropout,
        )

    def forward(self, sentence, in_chans, in_times):
        # Pass keyword arguments explicitly: ST_ECGFormer.forward's 2nd positional arg is
        # `mask_bool_matrix`, NOT `in_chan_matrix`!
        all_tokens = self.backbone(
            sentence,
            mask_bool_matrix=None,
            in_chan_matrix=in_chans,
            in_time_matrix=in_times,
            return_all_tokens=True,
        )
        cls_feature = all_tokens[:, 0]
        return self.head(cls_feature)


@hydra.main(config_path='../../conf', config_name='config', version_base=None)
def main(cfg: DictConfig):
    rank, local_rank, world_size, device = setup()
    set_seed(cfg.data.split_seed, rank)

    paths = cfg.experiment.heartlang_data_paths
    train_sentences = torch.from_numpy(np.load(paths.train_sentences)).float()
    train_in_chans = torch.from_numpy(np.load(paths.train_in_chans)).long()
    train_in_times = torch.from_numpy(np.load(paths.train_in_times)).long()
    train_labels = torch.from_numpy(np.load(paths.train_labels))

    val_sentences = torch.from_numpy(np.load(paths.val_sentences)).float()
    val_in_chans = torch.from_numpy(np.load(paths.val_in_chans)).long()
    val_in_times = torch.from_numpy(np.load(paths.val_in_times)).long()
    val_labels = torch.from_numpy(np.load(paths.val_labels))

    test_sentences = torch.from_numpy(np.load(paths.test_sentences)).float()
    test_in_chans = torch.from_numpy(np.load(paths.test_in_chans)).long()
    test_in_times = torch.from_numpy(np.load(paths.test_in_times)).long()
    test_labels = torch.from_numpy(np.load(paths.test_labels))

    if cfg.experiment.type in ('classification', 'multi-label classification'):
        train_labels, val_labels, test_labels = train_labels.long(), val_labels.long(), test_labels.long()
    else:
        train_labels, val_labels, test_labels = train_labels.float(), val_labels.float(), test_labels.float()

    if 'target_column_idx' in cfg.experiment and cfg.experiment.target_column_idx is not None:
        col_idx = cfg.experiment.target_column_idx
        train_labels = train_labels[:, col_idx]
        val_labels = val_labels[:, col_idx]
        test_labels = test_labels[:, col_idx]

    label_mean, label_std = None, None
    if cfg.experiment.type == 'regression':
        label_mean = train_labels.mean(dim=0, keepdim=True)
        label_std = train_labels.std(dim=0, keepdim=True)
        label_std = torch.where(label_std == 0, torch.ones_like(label_std), label_std)
        train_labels = (train_labels - label_mean) / label_std
        val_labels = (val_labels - label_mean) / label_std
        test_labels = (test_labels - label_mean) / label_std

    test_record_ids = None
    if 'test_record_ids' in paths and paths.test_record_ids and os.path.isfile(paths.test_record_ids):
        test_record_ids = np.load(paths.test_record_ids)

    train_dataset = HeartLangFineTuneDataset(train_sentences, train_in_chans, train_in_times, train_labels)
    val_dataset = HeartLangFineTuneDataset(val_sentences, val_in_chans, val_in_times, val_labels)
    test_dataset = HeartLangFineTuneDataset(test_sentences, test_in_chans, test_in_times, test_labels)

    backbone = ST_ECGFormer(
        seq_len=cfg.model.seq_len,
        time_window=cfg.model.time_window,
        depth=cfg.model.depth,
        embed_dim=cfg.model.embed_dim,
        heads=cfg.model.heads,
        mlp_dim=cfg.model.mlp_dim,
    )

    if rank == 0:
        log.info(f"Loading pretrained HeartLang weights from: {cfg.model.pretrained_model_path}")
    checkpoint = torch.load(cfg.model.pretrained_model_path, map_location='cpu', weights_only=False)
    pretrained_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    backbone_dict = {
        k: v for k, v in pretrained_dict.items()
        if k in backbone.state_dict() and "lm_head" not in k and "mask_token" not in k
    }
    backbone.load_state_dict(backbone_dict, strict=False)

    model = HeartLangFineTuningModel(
        backbone=backbone,
        feature_dim=cfg.model.embed_dim,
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

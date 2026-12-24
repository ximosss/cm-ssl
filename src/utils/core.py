import csv
import logging
import os
import random
from typing import Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassCohenKappa,
    MulticlassF1Score,
    MultilabelAccuracy,
    MultilabelAUROC,
    MultilabelAveragePrecision,
    MultilabelF1Score,
)
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score
from tqdm import tqdm
from hydra.utils import to_absolute_path as _hydra_to_abs_path

log = logging.getLogger(__name__)


def resolve_path(path: str) -> str:
    """Resolve relative paths against the original working directory when Hydra chdir is enabled."""
    if not path:
        return path
    if os.path.isabs(path) or os.path.exists(path):
        return path
    try:
        resolved = _hydra_to_abs_path(path)
        if os.path.exists(resolved):
            return resolved
        return resolved
    except Exception:
        return path


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def set_seed(seed: int, rank: int = 0):
    np.random.seed(seed + rank)
    random.seed(seed + rank)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup() -> Tuple[int, int, int, torch.device]:
    """Initialize DDP when launched via torchrun; otherwise run cleanly on single GPU/CPU."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend)
        rank = int(os.environ['RANK'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        world_size = int(os.environ['WORLD_SIZE'])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup():
    if is_distributed():
        dist.destroy_process_group()


def barrier():
    if is_distributed():
        dist.barrier()


def normalize_features(
    train_features: torch.Tensor,
    val_features: torch.Tensor,
    test_features: torch.Tensor,
    mode: str = "per_sample",
    eps: float = 1e-6,
):
    """Normalize physiological waveform tensors.

    Supported modes:
      - ``per_sample`` (default): per-segment z-score normalization along the time axis
        (dim=-1). Preserves waveform morphology and matches PaPaGei / standard ECG-PPG protocols.
      - ``global``: scalar mean/std computed across all training samples and timepoints.
      - ``none``: return tensors unchanged.
    """
    if mode == "none":
        return train_features, val_features, test_features

    if mode == "per_sample":
        def _norm_segment(x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True)
            std = torch.where(std < eps, torch.ones_like(std), std)
            return (x - mean) / std

        return _norm_segment(train_features), _norm_segment(val_features), _norm_segment(test_features)

    if mode == "global":
        reduce_dims = (0, -1) if train_features.ndim >= 2 else (0,)
        mean = train_features.mean(dim=reduce_dims, keepdim=True)
        std = train_features.std(dim=reduce_dims, keepdim=True)
        std = torch.where(std < eps, torch.ones_like(std), std)
        return (
            (train_features - mean) / std,
            (val_features - mean) / std,
            (test_features - mean) / std,
        )

    raise ValueError(f"Unknown feature normalization mode: '{mode}'. Use 'per_sample', 'global', or 'none'.")


def build_prediction_head(
    feature_dim: int,
    num_outputs: int,
    head_type: str = "mlp",
    hidden_dim: Optional[int] = None,
    dropout: float = 0.0,
) -> nn.Module:
    """Build a standardized downstream prediction head shared across CM-SSL and all baselines."""
    if head_type == "linear":
        return nn.Linear(feature_dim, num_outputs)
    if head_type == "mlp":
        h_dim = hidden_dim if hidden_dim is not None else feature_dim
        layers = [nn.Linear(feature_dim, h_dim), nn.GELU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(h_dim, num_outputs))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown head_type: '{head_type}'. Expected 'mlp' or 'linear'.")


def build_loss_fn(task_type: str, regression_loss: str = "l1") -> nn.Module:
    if task_type == 'classification':
        return nn.CrossEntropyLoss()
    if task_type == 'multi-label classification':
        return nn.BCEWithLogitsLoss()
    if task_type == 'regression':
        if regression_loss.lower() == 'mse':
            return nn.MSELoss()
        if regression_loss.lower() == 'l1':
            return nn.L1Loss()
        if regression_loss.lower() == 'huber':
            return nn.SmoothL1Loss()
        raise ValueError(f"Unknown regression_loss: '{regression_loss}'.")
    raise ValueError(f"Unknown task_type: '{task_type}'.")


class StandardSignalDataset(Dataset):
    """Standard 1D physiological signal dataset returning (C, L) tensors and labels."""

    def __init__(self, data, labels, target_length: int = 1250, target_channels: int = 1, lead_index: int = 1):
        self.data = data
        self.labels = labels
        self.target_length = target_length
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

        return x, y


def get_metrics(task_type: str, num_classes: int, device: torch.device, num_outputs: int = 1):
    if task_type == 'classification':
        return MetricCollection({
            'AUROC': MulticlassAUROC(num_classes=num_classes, average="macro"),
            'AUC_PR': MulticlassAveragePrecision(num_classes=num_classes, average="macro"),
            'BalancedAccuracy': MulticlassAccuracy(num_classes=num_classes, average="macro"),
            'CohenKappa': MulticlassCohenKappa(num_classes=num_classes),
            'F1_weighted': MulticlassF1Score(num_classes=num_classes, average='weighted'),
        }).to(device)
    elif task_type == 'multi-label classification':
        return MetricCollection({
            'AUROC': MultilabelAUROC(num_labels=num_classes, average="macro"),
            'AUC_PR': MultilabelAveragePrecision(num_labels=num_classes, average="macro"),
            'Accuracy': MultilabelAccuracy(num_labels=num_classes, average="macro"),
            'F1_weighted': MultilabelF1Score(num_labels=num_classes, average='weighted'),
        }).to(device)
    elif task_type == 'regression':
        return MetricCollection({
            'MAE': MeanAbsoluteError(),
            'RMSE': MeanSquaredError(squared=False),
            'R2': R2Score(),
        }).to(device)
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def get_selection_metric_spec(task_type: str) -> Tuple[str, bool]:
    """Return (metric_name, higher_is_better) used for checkpoint selection & early stopping."""
    if task_type == 'classification':
        return 'BalancedAccuracy', True
    if task_type == 'multi-label classification':
        return 'AUROC', True
    if task_type == 'regression':
        return 'MAE', False
    raise ValueError(f"Unknown task type: {task_type}")


def _unpack_batch(batch, device):
    """Support both (x, y) and ((x1, x2, ...), y) or (x1, x2, ..., y) batches."""
    if len(batch) == 2:
        inputs, y = batch
        if isinstance(inputs, (tuple, list)):
            inputs = tuple(t.to(device, non_blocking=True) for t in inputs)
            batch_size = inputs[0].size(0)
        else:
            inputs = inputs.to(device, non_blocking=True)
            batch_size = inputs.size(0)
    else:
        *input_list, y = batch
        inputs = tuple(t.to(device, non_blocking=True) for t in input_list)
        batch_size = inputs[0].size(0)
    y = y.to(device, non_blocking=True)
    return inputs, y, batch_size


def _forward_model(model, inputs):
    if isinstance(inputs, tuple):
        return model(*inputs)
    return model(inputs)


def _align_outputs_and_targets(outputs: torch.Tensor, y: torch.Tensor, task_type: str):
    if task_type == 'regression':
        if outputs.ndim == 2 and outputs.shape[1] == 1 and y.ndim == 1:
            outputs = outputs.squeeze(1)
        elif y.ndim == 2 and y.shape[1] == 1 and outputs.ndim == 1:
            y = y.squeeze(1)
        elif outputs.ndim == 2 and outputs.shape[1] == 1 and y.ndim == 2 and y.shape[1] == 1:
            outputs = outputs.squeeze(1)
            y = y.squeeze(1)
    elif task_type == 'classification':
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
    return outputs, y


def train_one_epoch(
    epoch,
    model,
    dataloader,
    optimizer,
    loss_fn,
    metrics,
    writer,
    global_step,
    rank,
    device,
    task_type='classification',
    num_outputs=1,
):
    model.train()
    metrics.reset()
    total_loss = torch.tensor(0.0, device=device)
    total_samples = torch.tensor(0.0, device=device)

    pbar = tqdm(dataloader, desc=f"Training Epoch {epoch}", disable=(rank != 0))

    for batch in pbar:
        inputs, y, batch_size = _unpack_batch(batch, device)

        y_origin = y
        y_loss = y.float() if task_type == 'multi-label classification' else y

        optimizer.zero_grad()
        outputs = _forward_model(model, inputs)
        outputs_aligned, y_loss_aligned = _align_outputs_and_targets(outputs, y_loss, task_type)

        loss = loss_fn(outputs_aligned, y_loss_aligned)
        total_loss += loss.detach() * batch_size
        total_samples += batch_size

        loss.backward()
        optimizer.step()

        preds_detached = outputs_aligned.detach()
        if task_type == 'regression':
            metrics.update(preds_detached, y_loss_aligned.detach())
        elif task_type == 'multi-label classification':
            metrics.update(torch.sigmoid(preds_detached), y_origin.detach().long())
        else:
            _, y_metric = _align_outputs_and_targets(preds_detached, y_origin.detach(), task_type)
            metrics.update(preds_detached, y_metric.long())

        if rank == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            if writer is not None:
                writer.add_scalar('Loss/train_step', loss.item(), global_step)
                writer.add_scalar('LR/step', optimizer.param_groups[0]['lr'], global_step)

        global_step += 1

    epoch_metrics = metrics.compute()
    if is_distributed():
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
    avg_loss = total_loss.item() / max(1.0, total_samples.item())
    return avg_loss, epoch_metrics, global_step


def evaluate(
    model,
    dataloader,
    loss_fn,
    metrics,
    device,
    rank,
    task_type='classification',
    num_outputs=1,
    label_mean=None,
    label_std=None,
):
    model.eval()
    metrics.reset()
    total_loss = torch.tensor(0.0, device=device)
    total_samples = torch.tensor(0.0, device=device)
    pbar = tqdm(dataloader, desc='Evaluating', disable=(rank != 0))

    with torch.no_grad():
        for batch in pbar:
            inputs, y, batch_size = _unpack_batch(batch, device)

            y_origin = y
            y_loss = y.float() if task_type == 'multi-label classification' else y

            outputs = _forward_model(model, inputs)
            outputs_aligned, y_loss_aligned = _align_outputs_and_targets(outputs, y_loss, task_type)

            loss = loss_fn(outputs_aligned, y_loss_aligned)
            total_loss += loss.detach() * batch_size
            total_samples += batch_size

            if task_type == 'regression':
                preds_eval = outputs_aligned
                y_eval = y_loss_aligned
                if label_mean is not None and label_std is not None:
                    mean = label_mean.to(device, non_blocking=True)
                    std = label_std.to(device, non_blocking=True)
                    if preds_eval.ndim == 1 and mean.ndim > 1:
                        mean = mean.squeeze()
                        std = std.squeeze()
                    preds_eval = preds_eval * std + mean
                    y_eval = y_eval * std + mean
                metrics.update(preds_eval, y_eval)
            elif task_type == 'multi-label classification':
                metrics.update(torch.sigmoid(outputs_aligned), y_origin.detach().long())
            else:
                _, y_metric = _align_outputs_and_targets(outputs_aligned, y_origin.detach(), task_type)
                metrics.update(outputs_aligned, y_metric.long())

    epoch_metrics = metrics.compute()
    if is_distributed():
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
    avg_loss = total_loss.item() / max(1.0, total_samples.item())
    return avg_loss, epoch_metrics


def get_all_possible_metric_names():
    classification_metrics = ['AUROC', 'AUC_PR', 'BalancedAccuracy', 'CohenKappa', 'F1_weighted', 'Accuracy']
    single_regression_metrics = ['MAE', 'RMSE', 'R2']
    all_metrics = set(classification_metrics + single_regression_metrics)
    return ['model_name', 'task_name', 'seed', 'num_params'] + sorted(list(all_metrics))


def _aggregate_by_record_id(predictions: torch.Tensor, labels: torch.Tensor, record_ids: np.ndarray, task_type: str):
    """Aggregate window-level predictions to recording level (e.g., for PhysioNet2017)."""
    unique_ids = []
    seen = set()
    for rid in record_ids:
        key = rid.item() if hasattr(rid, 'item') else rid
        if key not in seen:
            seen.add(key)
            unique_ids.append(key)

    agg_preds = []
    agg_labels = []
    record_ids_list = [r.item() if hasattr(r, 'item') else r for r in record_ids]
    idx_map = {}
    for idx, rid in enumerate(record_ids_list):
        idx_map.setdefault(rid, []).append(idx)

    for rid in unique_ids:
        idxs = idx_map[rid]
        p_group = predictions[idxs]
        l_group = labels[idxs]
        if task_type == 'classification':
            agg_preds.append(F.softmax(p_group, dim=-1).mean(dim=0))
            agg_labels.append(l_group[0])
        elif task_type == 'multi-label classification':
            agg_preds.append(p_group.mean(dim=0))
            agg_labels.append(l_group[0])
        else:
            agg_preds.append(p_group.mean(dim=0))
            agg_labels.append(l_group.mean(dim=0))

    return torch.stack(agg_preds), torch.stack(agg_labels)


def test_and_save_predictions(
    model,
    dataloader,
    metrics,
    device,
    rank,
    world_size,
    writer,
    cfg,
    label_mean=None,
    label_std=None,
    record_ids: Optional[np.ndarray] = None,
):
    """Evaluate best model on rank 0 using an unpadded DataLoader to avoid DDP duplicate-sample bias."""
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.eval()
    final_metrics = None

    if rank == 0:
        metrics.reset()
        all_preds = []
        all_labels = []
        task_type = cfg.experiment.type

        pbar = tqdm(dataloader, desc='Final Testing & Saving Predictions')
        with torch.no_grad():
            for batch in pbar:
                inputs, y, _ = _unpack_batch(batch, device)
                y_origin = y
                outputs = _forward_model(raw_model, inputs)
                outputs_aligned, y_aligned = _align_outputs_and_targets(outputs, y_origin, task_type)

                if task_type == 'regression':
                    preds_eval = outputs_aligned
                    y_eval = y_aligned.float()
                    if label_mean is not None and label_std is not None:
                        mean = label_mean.to(device, non_blocking=True)
                        std = label_std.to(device, non_blocking=True)
                        if preds_eval.ndim == 1 and mean.ndim > 1:
                            mean = mean.squeeze()
                            std = std.squeeze()
                        preds_eval = preds_eval * std + mean
                        y_eval = y_eval * std + mean
                    all_preds.append(preds_eval.cpu())
                    all_labels.append(y_eval.cpu())
                elif task_type == 'multi-label classification':
                    all_preds.append(torch.sigmoid(outputs_aligned).cpu())
                    all_labels.append(y_origin.cpu().long())
                else:
                    all_preds.append(outputs_aligned.cpu())
                    all_labels.append(y_aligned.cpu().long())

        preds_tensor = torch.cat(all_preds, dim=0)
        labels_tensor = torch.cat(all_labels, dim=0)

        if record_ids is not None and len(record_ids) == len(preds_tensor):
            log.info(
                f"Aggregating {len(preds_tensor)} window predictions to "
                f"{len(np.unique(record_ids))} recording-level predictions..."
            )
            preds_tensor, labels_tensor = _aggregate_by_record_id(
                preds_tensor, labels_tensor, record_ids, task_type
            )

        metrics.update(preds_tensor.to(device), labels_tensor.to(device))
        final_metrics = metrics.compute()

        all_predictions = preds_tensor.float().numpy()
        all_labels_np = labels_tensor.numpy()

        log.info("\n--- Final Test Results ---")
        log.info(f"Total test samples evaluated: {all_predictions.shape[0]}")
        for name, value in final_metrics.items():
            log.info(f"  Test {name}: {value.item():.4f}")
            if writer is not None:
                writer.add_scalar(f'Metrics/Test_{name}', value.item(), cfg.training.epochs)

        output_path = cfg.experiment.prediction_output_path
        if not output_path.endswith('.npz'):
            output_path += '.npz'
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savez(output_path, labels=all_labels_np, predictions=all_predictions)
        log.info(f"Predictions and labels saved to {os.path.abspath(output_path)}")

        summary_file = resolve_path(cfg.results.summary_file_path)
        fieldnames = get_all_possible_metric_names()
        num_params = sum(p.numel() for p in raw_model.parameters())

        results_row = {
            'model_name': cfg.model.name,
            'task_name': cfg.experiment.name,
            'seed': cfg.data.split_seed,
            'num_params': num_params,
        }
        for name, value in final_metrics.items():
            results_row[name] = f"{value.item():.4f}"

        summary_dir = os.path.dirname(summary_file)
        if summary_dir:
            os.makedirs(summary_dir, exist_ok=True)
        file_exists = os.path.isfile(summary_file)
        with open(summary_file, 'a', newline='', encoding='utf-8') as f:
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                csv_writer.writeheader()
            csv_writer.writerow(results_row)
        log.info(
            f"Aggregated results for model '{cfg.model.name}' on task '{cfg.experiment.name}' "
            f"saved to {summary_file}"
        )

    barrier()
    return final_metrics


def load_standard_splits(cfg):
    """Load pre-split feature/label .npy files, cast labels, normalize features & regression labels."""
    paths = cfg.experiment.data_paths

    train_features = torch.from_numpy(np.load(resolve_path(paths.train_features))).float()
    train_labels = torch.from_numpy(np.load(resolve_path(paths.train_labels)))
    val_features = torch.from_numpy(np.load(resolve_path(paths.val_features))).float()
    val_labels = torch.from_numpy(np.load(resolve_path(paths.val_labels)))
    test_features = torch.from_numpy(np.load(resolve_path(paths.test_features))).float()
    test_labels = torch.from_numpy(np.load(resolve_path(paths.test_labels)))

    if cfg.experiment.type in ('classification', 'multi-label classification'):
        train_labels = train_labels.long()
        val_labels = val_labels.long()
        test_labels = test_labels.long()
    else:
        train_labels = train_labels.float()
        val_labels = val_labels.float()
        test_labels = test_labels.float()

    if 'target_column_idx' in cfg.experiment and cfg.experiment.target_column_idx is not None:
        col_idx = cfg.experiment.target_column_idx
        log.info(f"Selecting target label from column index: {col_idx}")
        train_labels = train_labels[:, col_idx]
        val_labels = val_labels[:, col_idx]
        test_labels = test_labels[:, col_idx]

    norm_mode = cfg.data.get('normalization', 'per_sample')
    log.info(f"Normalizing features with mode: {norm_mode}")
    train_features, val_features, test_features = normalize_features(
        train_features, val_features, test_features, mode=norm_mode
    )

    label_mean, label_std = None, None
    if cfg.experiment.type == 'regression':
        log.info("Normalizing regression labels based on training set statistics...")
        label_mean = train_labels.mean(dim=0, keepdim=True)
        label_std = train_labels.std(dim=0, keepdim=True)
        label_std = torch.where(label_std == 0, torch.ones_like(label_std), label_std)
        train_labels = (train_labels - label_mean) / label_std
        val_labels = (val_labels - label_mean) / label_std
        test_labels = (test_labels - label_mean) / label_std

    test_record_ids = None
    if 'test_record_ids' in paths and paths.test_record_ids:
        rec_path = resolve_path(paths.test_record_ids)
        if os.path.isfile(rec_path):
            test_record_ids = np.load(rec_path)

    return (
        train_features,
        train_labels,
        val_features,
        val_labels,
        test_features,
        test_labels,
        label_mean,
        label_std,
        test_record_ids,
    )


def run_finetuning_pipeline(
    cfg,
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
    label_mean=None,
    label_std=None,
    test_record_ids: Optional[np.ndarray] = None,
):
    """Unified, bug-free fine-tuning, checkpointing, and testing loop for CM-SSL & all baselines."""
    log_dir = 'tensorboard_logs'
    checkpoints_dir = 'checkpoints'
    writer = None

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info("Starting fine-tuning for model=%s, task=%s, seed=%s", cfg.model.name, cfg.experiment.name, cfg.data.split_seed)
        log.info("Parameters: total=%d (%.2fM), trainable=%d (%.2fM)", total_params, total_params / 1e6, trainable_params, trainable_params / 1e6)
        log.info("Working directory: %s", os.getcwd())
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoints_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)

    barrier()

    if is_distributed():
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=(train_sampler is None),
        sampler=train_sampler,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
        sampler=val_sampler,
    )
    # Non-distributed test loader evaluated on rank 0 -> zero duplicate padding samples!
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
    )

    model = model.to(device)

    if cfg.training.finetune_mode == 'linear_probing':
        if rank == 0:
            log.info("Mode: Linear Probing. Freezing backbone.")
        for param in model.backbone.parameters():
            param.requires_grad = False
        optimizer = torch.optim.AdamW(
            model.head.parameters(),
            lr=cfg.training.optimizer.lr,
            weight_decay=cfg.training.optimizer.weight_decay,
        )
    elif cfg.training.finetune_mode == 'full_finetuning':
        if rank == 0:
            log.info("Mode: Full Fine-tuning. Training all parameters.")
        param_groups = [
            {'params': model.backbone.parameters(), 'lr': cfg.training.optimizer.backbone_lr},
            {'params': model.head.parameters(), 'lr': cfg.training.optimizer.lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.training.optimizer.weight_decay)
    else:
        raise ValueError(f"Unknown finetune_mode: {cfg.training.finetune_mode}")

    scheduler = None
    if cfg.training.scheduler.type == 'cosine':
        # Stepped once per epoch -> T_max MUST be epochs (not len(train_loader) * epochs).
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.training.epochs)
        )

    if is_distributed():
        ddp_kwargs = {'device_ids': [local_rank]} if device.type == 'cuda' else {}
        model = DDP(model, find_unused_parameters=True, **ddp_kwargs)

    regression_loss = cfg.training.get('regression_loss', 'l1')
    loss_fn = build_loss_fn(cfg.experiment.type, regression_loss=regression_loss)

    train_metrics = get_metrics(cfg.experiment.type, num_classes=cfg.experiment.num_outputs, device=device, num_outputs=cfg.experiment.num_outputs)
    val_metrics = get_metrics(cfg.experiment.type, num_classes=cfg.experiment.num_outputs, device=device, num_outputs=cfg.experiment.num_outputs)

    metric_key, higher_is_better = get_selection_metric_spec(cfg.experiment.type)
    best_val_metric = -float('inf') if higher_is_better else float('inf')
    early_stopping_counter = 0
    best_model_path = os.path.join(checkpoints_dir, 'best_finetuned_model.pth')

    global_step = 0
    for epoch in range(1, cfg.training.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(epoch)

        train_loss, _, global_step = train_one_epoch(
            epoch,
            model,
            train_loader,
            optimizer,
            loss_fn,
            train_metrics,
            writer,
            global_step,
            rank,
            device,
            task_type=cfg.experiment.type,
            num_outputs=cfg.experiment.num_outputs,
        )

        if scheduler is not None:
            scheduler.step()

        val_loss, val_epoch_metrics = evaluate(
            model,
            val_loader,
            loss_fn,
            val_metrics,
            device,
            rank,
            task_type=cfg.experiment.type,
            num_outputs=cfg.experiment.num_outputs,
            label_mean=label_mean,
            label_std=label_std,
        )

        early_stop_signal = torch.tensor(0.0, device=device)

        if rank == 0:
            log.info(f"--- Epoch {epoch}/{cfg.training.epochs} Summary ---")
            log.info(f"Train Loss: {train_loss:.4f}; Val Loss: {val_loss:.4f}")
            for name, value in val_epoch_metrics.items():
                log.info(f"  Val {name}: {value.item():.4f}")
            if writer is not None:
                writer.add_scalar('Loss/train_epoch', train_loss, epoch)
                writer.add_scalar('Loss/val_epoch', val_loss, epoch)
                for name, value in val_epoch_metrics.items():
                    writer.add_scalar(f'Metrics/Val_{name}', value.item(), epoch)

            raw_metric = val_epoch_metrics.get(metric_key, None)
            current_metric = raw_metric.item() if raw_metric is not None else val_loss
            is_better = (current_metric > best_val_metric) if higher_is_better else (current_metric < best_val_metric)

            if is_better:
                best_val_metric = current_metric
                state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
                torch.save(state_to_save, best_model_path)
                log.info(f"Validation {metric_key} improved to {best_val_metric:.4f}. Saved to {best_model_path}")
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1
                log.info(f"Validation {metric_key} did not improve. Counter: {early_stopping_counter}/{cfg.training.early_stopping.patience}")

            if early_stopping_counter >= cfg.training.early_stopping.patience:
                log.info("Early stopping triggered.")
                early_stop_signal.fill_(1.0)

        if is_distributed():
            dist.broadcast(early_stop_signal, src=0)
        if early_stop_signal.item() == 1.0:
            break

    barrier()

    # Load best checkpoint on ALL ranks (fixes the rank==0-only DDP checkpoint bug).
    if os.path.exists(best_model_path):
        best_state = torch.load(best_model_path, map_location=device, weights_only=False)
        target_model = model.module if isinstance(model, DDP) else model
        target_model.load_state_dict(best_state)
        if rank == 0:
            log.info(f"Loaded best model weights from {best_model_path} on all ranks.")
    elif rank == 0:
        log.warning("No best model checkpoint found; evaluating final-epoch weights.")

    barrier()

    test_metrics = get_metrics(
        cfg.experiment.type,
        num_classes=cfg.experiment.num_outputs,
        device=device,
        num_outputs=cfg.experiment.num_outputs,
    )
    final_metrics = test_and_save_predictions(
        model=model,
        dataloader=test_loader,
        metrics=test_metrics,
        device=device,
        rank=rank,
        world_size=world_size,
        writer=writer,
        cfg=cfg,
        label_mean=label_mean,
        label_std=label_std,
        record_ids=test_record_ids,
    )

    if rank == 0:
        if writer is not None:
            writer.close()
        log.info("Fine-tuning finished.")

    return final_metrics

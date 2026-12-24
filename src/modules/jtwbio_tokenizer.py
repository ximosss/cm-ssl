import math
import torch
import torch.nn as nn
import lightning as L
from einops import rearrange

from .vector_quantization import NormEMAVectorQuantizer
from ..utils.optim import LayerDecayValueAssigner, get_parameter_groups_custom


class Temporal_Encoder(nn.Module):
    def __init__(self, patch_size, D_embed, num_patches=10, used_channel=None):
        super().__init__()
        if used_channel is None:
            used_channel = [0, 1]
        self.patch_size = patch_size
        self.D_embed = D_embed
        self.num_patches = num_patches
        self.used_channel = list(used_channel)
        num_channel = len(self.used_channel)

        self.linear = nn.Linear(in_features=num_channel * patch_size, out_features=D_embed)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = x[:, :, self.used_channel, :]
        n_t = x.shape[1]
        x = rearrange(x, 'b n_t c t -> (b n_t) (c t)')
        x = self.linear(x)
        x = self.gelu(x)
        x = rearrange(x, '(b n_t) d_embed -> b n_t d_embed', n_t=n_t)
        return x  # output_shape: (B, N_t, D_embed)


class Positioning_Encoding(nn.Module):
    def __init__(self, D_embed, max_seq_length: int = 1250):
        super().__init__()
        self.D_embed = D_embed
        self.max_seq_length = max_seq_length

        pe = torch.zeros(max_seq_length, D_embed)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, D_embed, 2).float() * (-math.log(10000.0) / D_embed))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class Joint_Encoder(nn.Module):
    def __init__(self, D_embed, nhead=8, num_layers=4, drop_rate=0.1):
        super().__init__()
        self.D_embed = D_embed

        transformerlayer = nn.TransformerEncoderLayer(
            d_model=D_embed,
            nhead=nhead,
            dim_feedforward=D_embed * 4,
            dropout=drop_rate,
            activation=nn.GELU(),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(transformerlayer, num_layers)

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, D_q_embed, num_channels, patch_size, nhead=8, num_layers=4, drop_rate=0.1):
        super().__init__()
        self.D_q_embed = D_q_embed
        self.patch_size = patch_size
        self.num_channels = num_channels

        transformerlayer = nn.TransformerEncoderLayer(
            d_model=D_q_embed,
            nhead=nhead,
            dim_feedforward=D_q_embed * 4,
            dropout=drop_rate,
            activation=nn.GELU(),
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(transformerlayer, num_layers)
        self.mlp = nn.Sequential(
            nn.Linear(D_q_embed, 4 * D_q_embed),
            nn.GELU(),
            nn.Linear(4 * D_q_embed, 4 * D_q_embed),
            nn.GELU(),
            nn.Linear(4 * D_q_embed, self.num_channels * patch_size),
        )

    def forward(self, x_quantized):
        x = self.decoder(x_quantized)
        x = self.mlp(x)
        x_re = rearrange(x, 'b N_t (c t) -> b N_t c t', c=self.num_channels, t=self.patch_size)
        return x_re


class JTwBio_Tokenzier(L.LightningModule):
    def __init__(
        self,
        D_embed,
        num_patches,
        patch_size,
        max_seq_length,
        num_encoder_transformer_heads,
        num_decoder_transformer_heads,
        num_transformer_encoder_layers,
        num_transformer_decoder_layers,
        quantizer_num_embeddings,
        quantizer_embedding_dim,
        quantizer_commitment_beta,
        quantizer_kmeans_init: bool = False,
        quantizer_codebook_init_path: str = '',
        used_channel: list = None,
        ecg_weight: float = 1.0,
        ppg_weight: float = 1.0,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        layer_decay_rate: float = 0.75,
        lr_scheduler_type: str = 'cosine',
        warmup_epochs: int = 10,
        min_lr: float = 1e-6,
        total_epochs: int = 100,
        step_size: int = 10,
        gamma: float = 0.1,
    ):
        super().__init__()
        if used_channel is None:
            used_channel = [0, 1]

        self.save_hyperparameters()
        self.num_used_channels = len(self.hparams.used_channel)

        self.te = Temporal_Encoder(
            patch_size=patch_size,
            D_embed=D_embed,
            num_patches=num_patches,
            used_channel=used_channel,
        )
        self.pe = Positioning_Encoding(D_embed=D_embed, max_seq_length=max_seq_length)
        self.je = Joint_Encoder(
            D_embed=D_embed,
            nhead=num_encoder_transformer_heads,
            num_layers=num_transformer_encoder_layers,
        )
        self.proj = nn.Linear(D_embed, quantizer_embedding_dim)
        self.quantizer = NormEMAVectorQuantizer(
            num_embeddings=quantizer_num_embeddings,
            embedding_dim=quantizer_embedding_dim,
            commitment_beta=quantizer_commitment_beta,
            kmeans_init=quantizer_kmeans_init,
            codebook_init_path=quantizer_codebook_init_path,
        )
        self.de = Decoder(
            D_q_embed=quantizer_embedding_dim,
            num_channels=self.num_used_channels,
            patch_size=patch_size,
            nhead=num_decoder_transformer_heads,
            num_layers=num_transformer_decoder_layers,
        )

        self.ecg_loss = nn.L1Loss()
        self.ppg_loss = nn.L1Loss()

    def encode(self, x):
        x = self.te(x)
        x = self.pe(x)
        x = self.je(x)
        x = self.proj(x)
        return self.quantizer(x)

    def forward(self, x):
        x_q, quant_loss, embedding_indices = self.encode(x)
        re_x = self.de(x_q)
        return re_x, quant_loss, embedding_indices

    def _shared_step(self, batch):
        original_x = batch
        re_x, quant_loss, _ = self.forward(original_x)

        original_x_used_channels = batch[:, :, self.hparams.used_channel, :]
        original_x_flat = rearrange(original_x_used_channels, 'b n_t c t -> b c (n_t t)')
        re_x_flat = rearrange(re_x, 'b n_t c t -> b c (n_t t)')

        total_loss = quant_loss
        recon_ecg_loss = torch.tensor(0.0, device=self.device)
        recon_ppg_loss = torch.tensor(0.0, device=self.device)

        for i, channel_idx in enumerate(self.hparams.used_channel):
            original_signal = original_x_flat[:, i, :]
            re_signal = re_x_flat[:, i, :]

            if channel_idx == 0:  # ECG channel
                loss = self.ecg_loss(re_signal, original_signal)
                total_loss = total_loss + self.hparams.ecg_weight * loss
                recon_ecg_loss = loss
            elif channel_idx == 1:  # PPG channel
                loss = self.ppg_loss(re_signal, original_signal)
                total_loss = total_loss + self.hparams.ppg_weight * loss
                recon_ppg_loss = loss

        return {
            'total_loss': total_loss,
            'recon_ecg_loss': recon_ecg_loss,
            'recon_ppg_loss': recon_ppg_loss,
            'quant_loss': quant_loss,
        }

    def training_step(self, batch, batch_idx):
        metrics = self._shared_step(batch)
        self.log('train_recon_ecg_loss', metrics['recon_ecg_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('train_recon_ppg_loss', metrics['recon_ppg_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('train_quant_loss', metrics['quant_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('train_total_loss', metrics['total_loss'], on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return metrics['total_loss']

    def _log_codebook_stats(self, prefix: str):
        if hasattr(self.quantizer, 'embedding') and hasattr(self.quantizer.embedding, 'cluster_size'):
            codebook_cluster_size = self.quantizer.embedding.cluster_size
            total_embeddings = self.hparams.quantizer_num_embeddings
            zero_count = (codebook_cluster_size == 0).sum().item()

            self.log(f'{prefix}/quantizer_unused_codes', float(zero_count), on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log(f'{prefix}/quantizer_unused_codes_ratio', zero_count / total_embeddings, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log(f'{prefix}/quantizer_min_usage', codebook_cluster_size.min().item(), on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log(f'{prefix}/quantizer_max_usage', codebook_cluster_size.max().item(), on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log(f'{prefix}/quantizer_mean_usage', codebook_cluster_size.mean().item(), on_epoch=True, prog_bar=False, logger=True, sync_dist=True)

    def on_train_epoch_end(self):
        self._log_codebook_stats('train')

    def configure_optimizers(self):
        num_encoder_layers = self.hparams.num_transformer_encoder_layers
        num_decoder_layers = self.hparams.num_transformer_decoder_layers

        # Layer IDs: TE/PE (0) + JE layers (1..E) + proj (E+1) + DE layers (E+2..E+D+1) + quantizer/MLP (E+D+2)
        max_logical_layer_id = num_encoder_layers + num_decoder_layers + 2
        layer_decay_rate = self.hparams.layer_decay_rate
        layer_decay_values = [
            layer_decay_rate ** (max_logical_layer_id - i)
            for i in range(max_logical_layer_id + 1)
        ]

        layer_decay_assigner = LayerDecayValueAssigner(values=layer_decay_values, hparams=self.hparams)
        parameters_with_group = get_parameter_groups_custom(
            self,
            weight_decay=self.hparams.weight_decay,
            skip_list=['bias', 'norm'],
            get_num_layer=layer_decay_assigner.get_layer_id,
            get_layer_scale=layer_decay_assigner.get_scale,
            base_lr=self.hparams.learning_rate,
        )

        optimizer = torch.optim.AdamW(parameters_with_group, lr=self.hparams.learning_rate)

        if self.hparams.lr_scheduler_type == 'cosine':
            total_training_steps = None
            if (
                self.trainer is not None
                and self.trainer.estimated_stepping_batches is not None
                and self.trainer.estimated_stepping_batches > 0
                and self.trainer.estimated_stepping_batches != float('inf')
            ):
                total_training_steps = int(self.trainer.estimated_stepping_batches)
            else:
                estimated_steps_per_epoch = 1000
                total_training_steps = max(1, int(self.hparams.total_epochs * estimated_steps_per_epoch))

            max_epochs = (
                self.trainer.max_epochs
                if (self.trainer is not None and self.trainer.max_epochs and self.trainer.max_epochs > 0)
                else max(1, self.hparams.total_epochs)
            )
            steps_per_epoch = max(1, total_training_steps // max_epochs)
            warmup_steps = min(int(self.hparams.warmup_epochs * steps_per_epoch), max(0, total_training_steps - 1))

            min_lr_ratio = min(1.0, max(0.0, self.hparams.min_lr / max(self.hparams.learning_rate, 1e-12)))
            warmup_init_ratio = 0.01

            def lr_lambda(current_step: int) -> float:
                if warmup_steps > 0 and current_step < warmup_steps:
                    progress = current_step / float(warmup_steps)
                    return warmup_init_ratio + (1.0 - warmup_init_ratio) * progress
                decay_steps = max(1, total_training_steps - warmup_steps)
                progress = min(1.0, max(0.0, (current_step - warmup_steps) / float(decay_steps)))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1,
                    "name": "lr_scheduler",
                },
            }

        elif self.hparams.lr_scheduler_type == 'steplr':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=self.hparams.step_size,
                gamma=self.hparams.gamma,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                    "name": "lr_scheduler",
                },
            }

        elif self.hparams.lr_scheduler_type == 'reduce_on_plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=self.hparams.min_lr,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                    "monitor": "valid_total_loss",
                    "name": "lr_scheduler",
                },
            }

        return optimizer

    def validation_step(self, batch, batch_idx):
        metrics = self._shared_step(batch)
        self.log('valid_recon_ecg_loss', metrics['recon_ecg_loss'], on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('valid_recon_ppg_loss', metrics['recon_ppg_loss'], on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('valid_quant_loss', metrics['quant_loss'], on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('valid_total_loss', metrics['total_loss'], on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

    def on_validation_epoch_end(self):
        self._log_codebook_stats('valid')

    def test_step(self, batch, batch_idx):
        metrics = self._shared_step(batch)
        self.log('test_total_loss', metrics['total_loss'], on_epoch=True, sync_dist=True)
        self.log('test_recon_ecg_loss', metrics['recon_ecg_loss'], on_epoch=True, sync_dist=True)
        self.log('test_recon_ppg_loss', metrics['recon_ppg_loss'], on_epoch=True, sync_dist=True)
        self.log('test_quant_loss', metrics['quant_loss'], on_epoch=True, sync_dist=True)

    def on_train_end(self):
        if self.trainer.is_global_zero and self.trainer.datamodule is not None:
            val_dataloader = self.trainer.datamodule.val_dataloader()
            if val_dataloader is not None:
                print("\n--- Calculating final codebook usage on validation set (on_train_end hook) ---")
                self.calculate_current_codebook_usage(val_dataloader, distributed=False)

    @torch.no_grad()
    def calculate_current_codebook_usage(self, data_loader, distributed: bool = False):
        was_training = self.training
        self.eval()
        num_embeddings = self.hparams.quantizer_num_embeddings
        codebook_counts = torch.zeros(num_embeddings, dtype=torch.long, device=self.device)

        print("Calculating exact codebook usage...")
        for i, batch in enumerate(data_loader):
            signals = batch.float().to(self.device, non_blocking=True)
            _, _, embedding_indices = self.forward(signals)

            current_batch_indices = embedding_indices.view(-1)
            batch_bincount = torch.bincount(current_batch_indices, minlength=num_embeddings)
            codebook_counts += batch_bincount

            if i % 100 == 0:
                print(f"Processed {i} batches...")

        if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(codebook_counts, op=torch.distributed.ReduceOp.SUM)

        zero_cnt = (codebook_counts == 0).sum().item()
        print(f"Total tokens used: {codebook_counts.sum().item()}")
        print(f"STAT: {zero_cnt} tokens ({(zero_cnt / num_embeddings) * 100:.2f}%) never used in this dataset pass.")
        if was_training:
            self.train()
        return codebook_counts


# Clean alias while keeping original class name for checkpoint compatibility
JTwBio_Tokenizer = JTwBio_Tokenzier

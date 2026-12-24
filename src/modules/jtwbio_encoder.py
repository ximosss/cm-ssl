import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from einops import rearrange
from torchvision.ops import StochasticDepth

from .jtwbio_tokenizer import Temporal_Encoder, Positioning_Encoding, Joint_Encoder
from .vector_quantization import NormEMAVectorQuantizer


class Decoderremoved_Tokenzier(nn.Module):
    """Encoder + projection + vector quantizer extracted from Stage 1 JTwBio_Tokenzier."""

    def __init__(
        self,
        D_embed,
        num_patches,
        patch_size,
        max_seq_length,
        num_transformer_heads,
        num_transformer_encoder_layers,
        quantizer_num_embeddings,
        quantizer_embedding_dim,
        quantizer_commitment_beta,
        quantizer_kmeans_init: bool = False,
        quantizer_codebook_init_path: str = '',
        used_channel: list = None,
    ):
        super().__init__()
        if used_channel is None:
            used_channel = [0, 1]

        self.te = Temporal_Encoder(
            patch_size=patch_size,
            D_embed=D_embed,
            num_patches=num_patches,
            used_channel=used_channel,
        )
        self.pe = Positioning_Encoding(D_embed=D_embed, max_seq_length=max_seq_length)
        self.je = Joint_Encoder(
            D_embed=D_embed,
            nhead=num_transformer_heads,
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

    def load_stage1_weights(self, tokenizer_path: str):
        """Strictly load Stage 1 tokenizer weights (excluding the decoder `de.*`)."""
        checkpoint = torch.load(tokenizer_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        filtered_state_dict = {
            k: v for k, v in state_dict.items()
            if not k.startswith('de.')
        }
        missing, unexpected = self.load_state_dict(filtered_state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Failed to load Stage 1 tokenizer weights cleanly from '{tokenizer_path}'. "
                f"Missing keys: {missing}; Unexpected keys: {unexpected}"
            )

    def forward(self, x):
        x = self.te(x)
        x = self.pe(x)
        x = self.je(x)
        x = self.proj(x)
        x_q, quant_loss, embedding_indices = self.quantizer(x)
        return x_q, quant_loss, embedding_indices


DecoderRemovedTokenizer = Decoderremoved_Tokenzier


class Encoder(nn.Module):
    def __init__(
        self,
        in_dim,
        E_embed,
        max_seq_length,
        nhead,
        drop_rate,
        num_layers,
        stochastic_depth_prob: float = 0.1,
    ):
        super().__init__()

        self.linear_projection = nn.Linear(in_dim, E_embed)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, E_embed))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.pe = Positioning_Encoding(D_embed=E_embed, max_seq_length=max_seq_length)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=E_embed,
                nhead=nhead,
                dim_feedforward=E_embed * 4,
                dropout=drop_rate,
                activation=nn.GELU(),
                batch_first=True,
            )
            for _ in range(num_layers)
        ])

        # Apply stochastic depth only to the residual update (layer(out) - out) so
        # dropping a block behaves as an identity skip connection rather than zeroing activations.
        self.stochastic_depth = StochasticDepth(stochastic_depth_prob, "row")

    def forward(self, x, mask: torch.Tensor = None):
        proj = self.linear_projection(x)  # (B, n_t, E_embed)
        if mask is not None:
            mask_tokens = self.mask_token.expand_as(proj).to(dtype=proj.dtype)
            proj = torch.where(mask.unsqueeze(-1), mask_tokens, proj)

        out = self.pe(proj)
        for layer in self.layers:
            delta = layer(out) - out
            out = out + self.stochastic_depth(delta)
        return out


class JTwBio_Encoder(L.LightningModule):
    def __init__(
        self,
        E_in_dim,
        E_embed,
        E_nhead,
        E_drop_rate,
        E_num_layers,
        D_embed,
        num_patches,
        patch_size,
        max_seq_length,
        num_transformer_heads,
        num_transformer_encoder_layers,
        quantizer_num_embeddings,
        quantizer_embedding_dim,
        quantizer_commitment_beta,
        quantizer_kmeans_init: bool = False,
        quantizer_codebook_init_path: str = '',
        tokenizer_path: str = '',
        learning_rate: float = 1e-4,
        weight_decay: float = 0.05,
        warmup_ratio: float = 0.10,
        min_lr: float = 1e-6,
        stochastic_depth_prob: float = 0.1,
        tokenizer_used_channel: list = None,
        encoder_input_channel: int = 0,
        mask_ratio: float = 0.5,
        mask_loss_only: bool = True,
    ):
        super().__init__()
        if tokenizer_used_channel is None:
            tokenizer_used_channel = [0, 1]

        self.save_hyperparameters()

        self.tokenizer = Decoderremoved_Tokenzier(
            D_embed=D_embed,
            num_patches=num_patches,
            patch_size=patch_size,
            max_seq_length=max_seq_length,
            num_transformer_heads=num_transformer_heads,
            num_transformer_encoder_layers=num_transformer_encoder_layers,
            quantizer_num_embeddings=quantizer_num_embeddings,
            quantizer_embedding_dim=quantizer_embedding_dim,
            quantizer_commitment_beta=quantizer_commitment_beta,
            quantizer_kmeans_init=quantizer_kmeans_init,
            quantizer_codebook_init_path=quantizer_codebook_init_path,
            used_channel=self.hparams.tokenizer_used_channel,
        )

        if tokenizer_path and os.path.isfile(tokenizer_path):
            self.tokenizer.load_stage1_weights(tokenizer_path)
        elif tokenizer_path:
            raise FileNotFoundError(f"Stage 1 tokenizer checkpoint not found at: '{tokenizer_path}'")

        # Freeze tokenizer parameters and permanently disable EMA codebook updates.
        self.tokenizer.eval()
        self.tokenizer.quantizer.embedding.update = False
        for param in self.tokenizer.parameters():
            param.requires_grad = False

        self.encoder = Encoder(
            E_embed=E_embed,
            in_dim=E_in_dim,
            max_seq_length=max_seq_length,
            nhead=E_nhead,
            drop_rate=E_drop_rate,
            num_layers=E_num_layers,
            stochastic_depth_prob=stochastic_depth_prob,
        )

        self.prediction_head = nn.Linear(E_embed, quantizer_num_embeddings)

    def train(self, mode: bool = True):
        """Ensure frozen Stage 1 tokenizer always remains in eval mode with EMA disabled."""
        super().train(mode)
        self.tokenizer.eval()
        self.tokenizer.quantizer.embedding.update = False
        return self

    def _generate_patch_mask(self, batch_size: int, num_patches: int, device: torch.device):
        mask_ratio = float(self.hparams.mask_ratio)
        if mask_ratio <= 0.0:
            return None
        num_masked = max(1, min(num_patches - 1, int(round(num_patches * mask_ratio))))
        noise = torch.rand(batch_size, num_patches, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=device)
        mask.scatter_(1, ids_shuffle[:, :num_masked], True)
        return mask

    def forward(self, x, mask: torch.Tensor = None):
        self.tokenizer.eval()
        with torch.no_grad():
            _, _, target_indices = self.tokenizer(x)  # x.shape: (B, n_t, c, t)

        x_uni = x[:, :, self.hparams.encoder_input_channel, :]
        pred_features = self.encoder(x_uni, mask=mask)
        pred_logits = self.prediction_head(pred_features)
        return target_indices, pred_logits

    def _compute_loss_and_acc(self, batch):
        x = batch
        batch_size, num_patches = x.shape[0], x.shape[1]
        mask = self._generate_patch_mask(batch_size, num_patches, x.device)
        target_indices, pred_logits = self.forward(x, mask=mask)

        logits_flat = rearrange(pred_logits, 'b n c -> (b n) c')
        targets_flat = target_indices.view(-1)

        if mask is not None and self.hparams.mask_loss_only:
            mask_flat = mask.view(-1)
            loss = F.cross_entropy(logits_flat[mask_flat], targets_flat[mask_flat])
            preds = logits_flat[mask_flat].argmax(dim=-1)
            acc = (preds == targets_flat[mask_flat]).float().mean()
        else:
            loss = F.cross_entropy(logits_flat, targets_flat)
            preds = logits_flat.argmax(dim=-1)
            acc = (preds == targets_flat).float().mean()

        return loss, acc

    def training_step(self, batch, batch_idx):
        train_loss, train_acc = self._compute_loss_and_acc(batch)
        self.log('train_loss', train_loss, prog_bar=True, on_epoch=True, on_step=True, sync_dist=True)
        self.log('train_acc', train_acc, prog_bar=False, on_epoch=True, on_step=False, sync_dist=True)
        return train_loss

    def validation_step(self, batch, batch_idx):
        val_loss, val_acc = self._compute_loss_and_acc(batch)
        self.log('val_loss', val_loss, prog_bar=True, on_epoch=True, on_step=False, sync_dist=True)
        self.log('val_acc', val_acc, prog_bar=False, on_epoch=True, on_step=False, sync_dist=True)
        return val_loss

    def configure_optimizers(self):
        no_decay = ("bias", "norm", "layernorm", "mask_token")
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.named_parameters()
                    if p.requires_grad and p.ndim > 1 and not any(nd in n.lower() for nd in no_decay)
                ],
                "weight_decay": self.hparams.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.named_parameters()
                    if p.requires_grad and (p.ndim <= 1 or any(nd in n.lower() for nd in no_decay))
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=self.hparams.learning_rate)

        if (
            self.trainer is not None
            and self.trainer.estimated_stepping_batches is not None
            and self.trainer.estimated_stepping_batches > 0
            and self.trainer.estimated_stepping_batches != float('inf')
        ):
            num_training_steps = int(self.trainer.estimated_stepping_batches)
        elif self.trainer is not None and self.trainer.max_steps is not None and self.trainer.max_steps > 0:
            num_training_steps = int(self.trainer.max_steps)
        else:
            num_training_steps = max(
                1,
                len(self.trainer.datamodule.train_dataloader()) * max(1, self.trainer.max_epochs),
            )

        num_warmup_steps = min(
            int(num_training_steps * self.hparams.warmup_ratio),
            max(0, num_training_steps - 1),
        )
        min_lr_ratio = min(1.0, max(0.0, self.hparams.min_lr / max(self.hparams.learning_rate, 1e-12)))

        def lr_lambda(current_step: int) -> float:
            if num_warmup_steps > 0 and current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            decay_steps = max(1, num_training_steps - num_warmup_steps)
            progress = min(1.0, max(0.0, (current_step - num_warmup_steps) / float(decay_steps)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

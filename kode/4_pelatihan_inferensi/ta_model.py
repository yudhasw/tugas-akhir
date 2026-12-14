"""
ta_model.py
===========
Model M1 (baseline) dan M2 (baseline + bulan 12) dengan encoder ViT-B/16 yang sama.

  z   = rata-rata token [CLS] dari K irisan                       (768)
  M1: h = z_bl                                                    (768)
  M2: h = [z_bl || (z_12 - z_bl)]                                 (1536)
  kepala: LayerNorm - Dropout(p) - Linear(256) - GELU - Dropout(p) - Linear(1) -> logit

Dropout hanya ada di kepala klasifikasi; MC Dropout mengaktifkan lapisan ini saja.
"""

import timm
import torch
import torch.nn as nn

NAMA_VIT = "vit_base_patch16_224.augreg_in21k"


class Kepala(nn.Module):
    def __init__(self, d_in, p=0.3, d_hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(p), nn.Linear(d_in, d_hid), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(d_hid, 1))

    def forward(self, h):
        return self.net(h).squeeze(-1)


class ModelKonversi(nn.Module):
    def __init__(self, jenis="m1", nama=NAMA_VIT, pralatih=True, p_dropout=0.3,
                 bekukan_blok=0, grad_checkpoint=True):
        super().__init__()
        assert jenis in ("m1", "m2")
        self.jenis = jenis
        self.enc = timm.create_model(nama, pretrained=pralatih, num_classes=0)
        if grad_checkpoint and hasattr(self.enc, "set_grad_checkpointing"):
            self.enc.set_grad_checkpointing(True)
        if bekukan_blok > 0:
            # dengan gradient checkpointing, masukan blok pertama yang dilatih harus "requires_grad"
            self.enc.patch_embed.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
            for p in self.enc.patch_embed.parameters():
                p.requires_grad = False
            for blk in self.enc.blocks[:bekukan_blok]:
                for p in blk.parameters():
                    p.requires_grad = False
        d = self.enc.num_features
        self.kepala = Kepala(d if jenis == "m1" else 2 * d, p=p_dropout)

    def encode(self, x):
        """x: (B, K, H, W) satu sesi -> (B, d), rata-rata token [CLS] dari K irisan."""
        B, K, H, W = x.shape
        z = self.enc(x.reshape(B * K, 1, H, W).expand(-1, 3, -1, -1))
        return z.reshape(B, K, -1).mean(1)

    def representasi(self, x):
        """x: (B, 2, K, H, W)."""
        z_bl = self.encode(x[:, 0])
        if self.jenis == "m1":
            return z_bl
        z_12 = self.encode(x[:, 1])
        return torch.cat([z_bl, z_12 - z_bl], dim=1)

    def forward(self, x):
        return self.kepala(self.representasi(x))

    def param_groups(self, lr_enc, lr_kepala, wd):
        enc = [p for p in self.enc.parameters() if p.requires_grad]
        return [{"params": enc, "lr": lr_enc, "weight_decay": wd},
                {"params": self.kepala.parameters(), "lr": lr_kepala, "weight_decay": wd}]


def aktifkan_mc_dropout(model):
    """eval() untuk semua lapisan, kecuali Dropout di kepala diaktifkan (MC Dropout)."""
    model.eval()
    for m in model.kepala.modules():
        if isinstance(m, nn.Dropout):
            m.train()

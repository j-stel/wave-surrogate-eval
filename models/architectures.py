"""
architectures.py — the five U-Net variants compared in

    Stella, J. and Margetts, L. Influence of input configuration and neural
    network architecture for surrogate downscale modelling of coastal wave
    physics. Environmental Modelling & Software (under review).

Paper label  Class                        What it tests
-----------  ---------------------------  -----------------------------------------
M1           UNet2D_Baseline              2D U-Net, concatenation skips (reference)
M2           UNet2D_NoSkip                skip connections removed
M2a          UNet2D_AttentionSkip         additive attention-gated skips (Oktay et al., 2018)
M3           UNet3D_Separable             separable spatial (1xkxk) + temporal (3x1x1) 3D convs
M3a          UNet2D_TemporalAttention     2D U-Net + multi-head self-attention over time

Input shape:  (batch, time, lat, lon, channels)
Output shape: (batch, time, lat, lon, 1)   significant wave height, normalised

All models pad H and W (and T for M3) to multiples of 16 and crop back,
so any grid size works. Encoder channels: 64-128-256-512, bottleneck 1024.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Number of pooling levels in the U-Net encoder. Each level halves the spatial
# dims, so H, W (and T for 3D) must be divisible by 2^NUM_POOL_LEVELS = 16.
# The padding helpers below handle this automatically.
NUM_POOL_LEVELS = 4
DIVISOR = 2 ** NUM_POOL_LEVELS  # = 16


# =============================================================================
# Padding helpers — make any spatial dimensions work with the U-Net
# =============================================================================
# The U-Net encoder pools (halves) spatial dims at each level. After 4 levels,
# the bottleneck size is H/16 x W/16. The decoder then upsamples back.
# If H or W isn't divisible by 16, the upsample won't match the encoder size,
# causing a dimension mismatch at the skip connection concatenation.
#
# Solution: pad H and W to the nearest multiple of 16 BEFORE the encoder,
# then crop the output back to the original H, W after the decoder.
# We use reflect padding to avoid introducing artificial zero boundaries.
# =============================================================================

def _pad_to_divisible_2d(x, divisor=DIVISOR):
    """Pad a 4D tensor (B, C, H, W) so H and W are divisible by `divisor`.

    Returns:
        padded tensor, original (H, W) for later cropping
    """
    _, _, H, W = x.shape
    pad_h = (divisor - H % divisor) % divisor
    pad_w = (divisor - W % divisor) % divisor
    if pad_h > 0 or pad_w > 0:
        # F.pad format for 4D: (W_left, W_right, H_left, H_right)
        x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
    return x, H, W


def _crop_2d(x, H, W):
    """Crop a 4D tensor (B, C, H_pad, W_pad) back to original (H, W)."""
    return x[:, :, :H, :W]


def _pad_to_divisible_3d(x, divisor=DIVISOR):
    """Pad a 5D tensor (B, C, T, H, W) so T, H, W are all divisible by `divisor`.

    Returns:
        padded tensor, original (T, H, W) for later cropping
    """
    _, _, T, H, W = x.shape
    pad_t = (divisor - T % divisor) % divisor
    pad_h = (divisor - H % divisor) % divisor
    pad_w = (divisor - W % divisor) % divisor
    if pad_t > 0 or pad_h > 0 or pad_w > 0:
        # F.pad format for 5D: (W_left, W_right, H_left, H_right, T_left, T_right)
        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t), mode='reflect')
    return x, T, H, W


def _crop_3d(x, T, H, W):
    """Crop a 5D tensor (B, C, T_pad, H_pad, W_pad) back to original (T, H, W)."""
    return x[:, :, :T, :H, :W]


# =============================================================================
# Building blocks shared across architectures
# =============================================================================

class DoubleConv2d(nn.Module):
    """Two sequential [Conv2d -> BatchNorm -> ReLU] blocks.
    Uses 3x3 kernels with padding=1 so spatial dims are preserved."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class AttentionGate(nn.Module):
    """Attention gate for skip connections (Oktay et al., 2018).

    The gating signal (g) comes from the decoder (coarser, semantically richer).
    The skip features (x) come from the encoder (finer, more spatial detail).

    The gate learns a spatial mask [0,1] that filters encoder features before
    they are concatenated with decoder features. This lets the model suppress
    irrelevant low-level features and reduce noise in the skip pathway.

    How it works:
        1. Project g and x to the same intermediate dimension via 1x1 convs
        2. Add them element-wise and apply ReLU
        3. Collapse to a single-channel attention map via 1x1 conv + sigmoid
        4. Multiply the encoder features by this attention map
    """

    def __init__(self, F_g, F_x, F_int):
        """
        Args:
            F_g:   channels in the gating signal (decoder features)
            F_x:   channels in the skip features (encoder features)
            F_int: intermediate channel dimension (typically F_x // 2)
        """
        super().__init__()
        self.W_g = nn.Conv2d(F_g, F_int, kernel_size=1, bias=True)
        self.W_x = nn.Conv2d(F_x, F_int, kernel_size=1, bias=True)
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        Args:
            g: gating signal from decoder, shape (B, F_g, H, W)
            x: skip features from encoder, shape (B, F_x, H, W)
        Returns:
            gated skip features, shape (B, F_x, H, W)
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)  # (B, 1, H, W) — per-pixel gate
        return x * alpha


# =============================================================================
# STAGE 1 — E1: 2D U-Net baseline (static, no temporal information)
# =============================================================================
# Each timestep is processed independently by reshaping:
#   (B, T, H, W, C) -> (B*T, C, H, W)
# After the U-Net, reshape back:
#   (B*T, out_ch, H, W) -> (B, T, H, W, out_ch)
#
# Standard concatenation skip connections at every encoder-decoder level.
# 3x3 kernels throughout (padding=1 preserves spatial dims).
# Encoder: 4 levels + bottleneck (64 -> 128 -> 256 -> 512 -> 1024)
# Decoder: symmetric (1024 -> 512 -> 256 -> 128 -> 64 -> out_ch)
#
# H and W are automatically padded to multiples of 16 before the encoder
# and cropped back after the decoder, so ANY spatial dimensions work.
# =============================================================================

class UNet2D_Baseline(nn.Module):
    """M1: Static 2D U-Net with standard concat skip connections."""

    def __init__(self, in_channels, out_channels=1):
        """
        Args:
            in_channels: number of input variables (C dimension) — any value
            out_channels: number of output variables (1 for Hs)
        """
        super().__init__()

        # --- Encoder ---
        self.enc0 = DoubleConv2d(in_channels, 64)
        self.enc1 = DoubleConv2d(64, 128)
        self.enc2 = DoubleConv2d(128, 256)
        self.enc3 = DoubleConv2d(256, 512)
        self.bottleneck = DoubleConv2d(512, 1024)
        self.pool = nn.MaxPool2d(2)

        # --- Decoder ---
        # Input channels = upsampled decoder channels + skip channels (concat)
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2d(512 + 512, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2d(256 + 256, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2d(128 + 128, 128)

        self.up0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleConv2d(64 + 64, 64)

        # 1x1 conv to map to output channels
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, T, H, W, C) — any H, W, C
        Returns:
            (B, T, H, W, out_channels)
        """
        B, T, H, W, C = x.shape
        out_ch = self.final.out_channels

        # Reshape: treat each timestep as an independent sample
        x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)  # (B*T, C, H, W)

        # Pad H, W to multiples of 16 so pooling/upsampling is symmetric
        x, orig_H, orig_W = _pad_to_divisible_2d(x)

        # Encoder with skip connections saved
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        # Decoder with concat skip connections at every level
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))

        out = self.final(d0)  # (B*T, out_ch, H_pad, W_pad)

        # Crop back to original spatial dims
        out = _crop_2d(out, orig_H, orig_W)  # (B*T, out_ch, H, W)

        # Reshape back to (B, T, H, W, out_ch)
        out = out.permute(0, 2, 3, 1).reshape(B, T, H, W, out_ch)
        return out


# =============================================================================
# STAGE 2 — E2a: 2D U-Net with NO skip connections
# =============================================================================
# Identical to E1 but the decoder receives NO encoder features.
# The only information path is through the bottleneck.
# This ablation quantifies how much the skip connections contribute.
# Expected result: significant degradation in fine spatial detail.
# =============================================================================

class UNet2D_NoSkip(nn.Module):
    """M2: 2D U-Net with all skip connections removed."""

    def __init__(self, in_channels, out_channels=1):
        super().__init__()

        # --- Encoder (same as baseline) ---
        self.enc0 = DoubleConv2d(in_channels, 64)
        self.enc1 = DoubleConv2d(64, 128)
        self.enc2 = DoubleConv2d(128, 256)
        self.enc3 = DoubleConv2d(256, 512)
        self.bottleneck = DoubleConv2d(512, 1024)
        self.pool = nn.MaxPool2d(2)

        # --- Decoder (NO skip connections — only upsampled features) ---
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2d(512, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2d(256, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2d(128, 128)

        self.up0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleConv2d(64, 64)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        B, T, H, W, C = x.shape
        out_ch = self.final.out_channels
        x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)

        # Pad spatial dims
        x, orig_H, orig_W = _pad_to_divisible_2d(x)

        # Encoder (features computed but NOT passed to decoder)
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        # Decoder — no skip connections
        d3 = self.dec3(self.up3(b))
        d2 = self.dec2(self.up2(d3))
        d1 = self.dec1(self.up1(d2))
        d0 = self.dec0(self.up0(d1))

        out = self.final(d0)
        out = _crop_2d(out, orig_H, orig_W)
        out = out.permute(0, 2, 3, 1).reshape(B, T, H, W, out_ch)
        return out


# =============================================================================
# STAGE 2 — E2b: 2D U-Net with attention-gated skip connections
# =============================================================================
# Same architecture as E1, but each skip connection passes through an
# AttentionGate before concatenation. The decoder's upsampled features act
# as the gating signal to filter which encoder features are relevant.
# =============================================================================

class UNet2D_AttentionSkip(nn.Module):
    """M2a: 2D U-Net with attention-gated skip connections."""

    def __init__(self, in_channels, out_channels=1):
        super().__init__()

        # --- Encoder (same as baseline) ---
        self.enc0 = DoubleConv2d(in_channels, 64)
        self.enc1 = DoubleConv2d(64, 128)
        self.enc2 = DoubleConv2d(128, 256)
        self.enc3 = DoubleConv2d(256, 512)
        self.bottleneck = DoubleConv2d(512, 1024)
        self.pool = nn.MaxPool2d(2)

        # --- Attention gates (one per skip level) ---
        self.ag3 = AttentionGate(F_g=512, F_x=512, F_int=256)
        self.ag2 = AttentionGate(F_g=256, F_x=256, F_int=128)
        self.ag1 = AttentionGate(F_g=128, F_x=128, F_int=64)
        self.ag0 = AttentionGate(F_g=64,  F_x=64,  F_int=32)

        # --- Decoder ---
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2d(512 + 512, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2d(256 + 256, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2d(128 + 128, 128)

        self.up0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleConv2d(64 + 64, 64)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        B, T, H, W, C = x.shape
        out_ch = self.final.out_channels
        x = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2)

        # Pad spatial dims
        x, orig_H, orig_W = _pad_to_divisible_2d(x)

        # Encoder
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        # Decoder — encoder features are gated before concatenation
        up3 = self.up3(b)
        d3 = self.dec3(torch.cat([up3, self.ag3(g=up3, x=e3)], dim=1))

        up2 = self.up2(d3)
        d2 = self.dec2(torch.cat([up2, self.ag2(g=up2, x=e2)], dim=1))

        up1 = self.up1(d2)
        d1 = self.dec1(torch.cat([up1, self.ag1(g=up1, x=e1)], dim=1))

        up0 = self.up0(d1)
        d0 = self.dec0(torch.cat([up0, self.ag0(g=up0, x=e0)], dim=1))

        out = self.final(d0)
        out = _crop_2d(out, orig_H, orig_W)
        out = out.permute(0, 2, 3, 1).reshape(B, T, H, W, out_ch)
        return out


# =============================================================================
# STAGE 3 — E3a: 3D U-Net with separable convolutions (local temporal context)
# =============================================================================
# Uses separable 3D convolutions to independently control spatial and temporal
# receptive fields. This is physically motivated: in climate/ocean data, the
# spatial correlation scale is much larger than the temporal one.
#
# Each conv block applies:
#   1. Spatial conv: (1, K_s, K_s) — captures spatial patterns per timestep
#   2. Temporal conv: (K_t, 1, 1) — mixes information across timesteps
#
# T, H, W are all automatically padded to multiples of 16.
# =============================================================================

class DoubleSeparableConv3d(nn.Module):
    """Two sequential separable 3D conv blocks.

    Each block: spatial conv (1,K,K) -> BN -> ReLU -> temporal conv (3,1,1) -> BN -> ReLU
    Padding preserves all dimensions (T, H, W).
    """

    def __init__(self, in_ch, out_ch, spatial_k=5, temporal_k=3):
        super().__init__()
        sp = spatial_k // 2
        tp = temporal_k // 2

        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=(1, spatial_k, spatial_k),
                      padding=(0, sp, sp), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=(temporal_k, 1, 1),
                      padding=(tp, 0, 0), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=(1, spatial_k, spatial_k),
                      padding=(0, sp, sp), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=(temporal_k, 1, 1),
                      padding=(tp, 0, 0), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D_Separable(nn.Module):
    """M3: 3D U-Net with separable spatial-temporal convolutions."""

    def __init__(self, in_channels, out_channels=1, spatial_k=5, temporal_k=3,
                 use_attention_skips=False):
        super().__init__()

        # --- Encoder ---
        self.enc0 = DoubleSeparableConv3d(in_channels, 64, spatial_k, temporal_k)
        self.enc1 = DoubleSeparableConv3d(64, 128, spatial_k, temporal_k)
        self.enc2 = DoubleSeparableConv3d(128, 256, spatial_k, temporal_k)
        self.enc3 = DoubleSeparableConv3d(256, 512, spatial_k, temporal_k)
        self.bottleneck = DoubleSeparableConv3d(512, 1024, spatial_k, temporal_k)

        self.pool = nn.MaxPool3d(2)

        # --- Decoder ---
        self.up3 = nn.ConvTranspose3d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleSeparableConv3d(512 + 512, 512, spatial_k, temporal_k)

        self.up2 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleSeparableConv3d(256 + 256, 256, spatial_k, temporal_k)

        self.up1 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleSeparableConv3d(128 + 128, 128, spatial_k, temporal_k)

        self.up0 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleSeparableConv3d(64 + 64, 64, spatial_k, temporal_k)

        self.final = nn.Conv3d(64, out_channels, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, T, H, W, C) — any T, H, W, C
        Returns:
            (B, T, H, W, out_channels)
        """
        B, T, H, W, C = x.shape
        out_ch = self.final.out_channels

        # Reshape to 3D conv format: (B, C, T, H, W)
        x = x.permute(0, 4, 1, 2, 3)

        # Pad T, H, W to multiples of 16
        x, orig_T, orig_H, orig_W = _pad_to_divisible_3d(x)

        # Encoder
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        # Decoder with concat skip connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))

        out = self.final(d0)  # (B, out_ch, T_pad, H_pad, W_pad)

        # Crop back to original dims
        out = _crop_3d(out, orig_T, orig_H, orig_W)

        # Reshape to (B, T, H, W, out_ch)
        out = out.permute(0, 2, 3, 4, 1)
        return out


# =============================================================================
# STAGE 3 — E3b: 2D U-Net + factorized temporal self-attention
# =============================================================================
# This approach bolts temporal attention onto a 2D U-Net backbone.
# After each spatial conv block (in both encoder and decoder), we apply
# multi-head self-attention along the time dimension.
#
# How the temporal attention works:
#   1. Features have shape (B, C, T, H, W) — we process T as a sequence
#   2. Reshape to (B*H*W, T, C) — each spatial location becomes an
#      independent sequence of T tokens, each of dimension C
#   3. Apply multi-head self-attention: every timestep attends to every
#      other timestep at the same spatial location
#   4. Add learnable positional encoding so the model knows temporal order
#   5. Residual connection: output = input + attention(input)
#   6. Reshape back to (B, C, T, H, W)
# =============================================================================

class TemporalAttention(nn.Module):
    """Factorized temporal self-attention."""

    def __init__(self, channels, num_heads=4, max_timesteps=64):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )
        self.pos_enc = nn.Parameter(
            torch.randn(1, max_timesteps, channels) * 0.02
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W)
        Returns:
            (B, C, T, H, W)
        """
        B, C, T, H, W = x.shape
        x_r = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)
        x_pos = x_r + self.pos_enc[:, :T, :]
        x_norm = self.norm(x_pos)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_r = x_pos + attn_out
        x_r = x_r.reshape(B, H, W, T, C).permute(0, 4, 3, 1, 2)
        return x_r


class DoubleConv2d_WithTemporalAttn(nn.Module):
    """DoubleConv2d on 5D data: spatial conv per-timestep, then temporal attention.

    Flow: (B, C, T, H, W) -> per-timestep 2D conv -> temporal attention -> out
    """

    def __init__(self, in_ch, out_ch, num_heads=4):
        super().__init__()
        self.spatial_conv = DoubleConv2d(in_ch, out_ch)
        self.temporal_attn = TemporalAttention(out_ch, num_heads=num_heads)

    def forward(self, x):
        B, C, T, H, W = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x_2d = self.spatial_conv(x_2d)
        C_out = x_2d.shape[1]
        x_5d = x_2d.reshape(B, T, C_out, H, W).permute(0, 2, 1, 3, 4)
        x_5d = self.temporal_attn(x_5d)
        return x_5d


class UNet2D_TemporalAttention(nn.Module):
    """M3a: 2D U-Net backbone with factorized temporal attention.

    Pooling and upsampling operate on spatial dims only (H, W), preserving T.
    H and W are padded to multiples of 16 automatically.
    """

    def __init__(self, in_channels, out_channels=1, num_heads=4,
                 use_attention_skips=False):
        super().__init__()
        self.use_attention_skips = use_attention_skips

        # --- Encoder ---
        self.enc0 = DoubleConv2d_WithTemporalAttn(in_channels, 64, num_heads)
        self.enc1 = DoubleConv2d_WithTemporalAttn(64, 128, num_heads)
        self.enc2 = DoubleConv2d_WithTemporalAttn(128, 256, num_heads)
        self.enc3 = DoubleConv2d_WithTemporalAttn(256, 512, num_heads)
        self.bottleneck = DoubleConv2d_WithTemporalAttn(512, 1024, num_heads)

        self.pool = nn.MaxPool2d(2)

        # --- Decoder ---
        self.up3 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec3 = DoubleConv2d_WithTemporalAttn(512 + 512, 512, num_heads)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = DoubleConv2d_WithTemporalAttn(256 + 256, 256, num_heads)

        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec1 = DoubleConv2d_WithTemporalAttn(128 + 128, 128, num_heads)

        self.up0 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec0 = DoubleConv2d_WithTemporalAttn(64 + 64, 64, num_heads)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

        # Optional attention gates
        if use_attention_skips:
            self.ag3 = AttentionGate(512, 512, 256)
            self.ag2 = AttentionGate(256, 256, 128)
            self.ag1 = AttentionGate(128, 128, 64)
            self.ag0 = AttentionGate(64, 64, 32)

    def _pool_5d(self, x):
        """2D spatial pooling on 5D tensor: (B, C, T, H, W) -> (B, C, T, H/2, W/2)"""
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x = self.pool(x)
        _, _, H2, W2 = x.shape
        return x.reshape(B, T, C, H2, W2).permute(0, 2, 1, 3, 4)

    def _up_5d(self, x, up_layer):
        """2D transposed conv on 5D tensor: (B, C, T, H, W) -> (B, C', T, H*2, W*2)"""
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x = up_layer(x)
        C2, H2, W2 = x.shape[1], x.shape[2], x.shape[3]
        return x.reshape(B, T, C2, H2, W2).permute(0, 2, 1, 3, 4)

    def _gate_skip_5d(self, gate_layer, g, x):
        """2D attention gate on 5D tensors, applied per-timestep."""
        B, C_g, T, H, W = g.shape
        C_x = x.shape[1]
        g_2d = g.permute(0, 2, 1, 3, 4).reshape(B * T, C_g, H, W)
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(B * T, C_x, H, W)
        gated = gate_layer(g_2d, x_2d)
        return gated.reshape(B, T, C_x, H, W).permute(0, 2, 1, 3, 4)

    def forward(self, x):
        """
        Args:
            x: (B, T, H, W, C) — any T, H, W, C
        Returns:
            (B, T, H, W, out_channels)
        """
        B, T, H, W, C = x.shape
        out_ch = self.final.out_channels

        # Convert to (B, C, T, H, W)
        x = x.permute(0, 4, 1, 2, 3)

        # Pad H, W to multiples of 16 (T is preserved by 2D pooling, no need to pad)
        # We pad the last two dims of the 5D tensor
        _, _, _, cur_H, cur_W = x.shape
        pad_h = (DIVISOR - cur_H % DIVISOR) % DIVISOR
        pad_w = (DIVISOR - cur_W % DIVISOR) % DIVISOR
        if pad_h > 0 or pad_w > 0:
            # F.pad for 5D: (W_left, W_right, H_left, H_right, T_left, T_right)
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0), mode='reflect')

        # Encoder
        e0 = self.enc0(x)
        e1 = self.enc1(self._pool_5d(e0))
        e2 = self.enc2(self._pool_5d(e1))
        e3 = self.enc3(self._pool_5d(e2))
        b = self.bottleneck(self._pool_5d(e3))

        # Decoder
        up3 = self._up_5d(b, self.up3)
        skip3 = self._gate_skip_5d(self.ag3, up3, e3) if self.use_attention_skips else e3
        d3 = self.dec3(torch.cat([up3, skip3], dim=1))

        up2 = self._up_5d(d3, self.up2)
        skip2 = self._gate_skip_5d(self.ag2, up2, e2) if self.use_attention_skips else e2
        d2 = self.dec2(torch.cat([up2, skip2], dim=1))

        up1 = self._up_5d(d2, self.up1)
        skip1 = self._gate_skip_5d(self.ag1, up1, e1) if self.use_attention_skips else e1
        d1 = self.dec1(torch.cat([up1, skip1], dim=1))

        up0 = self._up_5d(d1, self.up0)
        skip0 = self._gate_skip_5d(self.ag0, up0, e0) if self.use_attention_skips else e0
        d0 = self.dec0(torch.cat([up0, skip0], dim=1))

        # Final 1x1 conv per timestep
        B_, C_, T_, H_, W_ = d0.shape
        d0_2d = d0.permute(0, 2, 1, 3, 4).reshape(B_ * T_, C_, H_, W_)
        out = self.final(d0_2d)

        # Crop back to original spatial dims
        out = out[:, :, :H, :W]  # (B*T, out_ch, H, W)

        out = out.reshape(B_, T_, out_ch, H, W).permute(0, 1, 3, 4, 2)
        return out


# =============================================================================
# Registry: maps experiment IDs to model classes for use by the driver script
# =============================================================================

MODEL_REGISTRY = {
    "M1":  UNet2D_Baseline,
    "M2":  UNet2D_NoSkip,
    "M2a": UNet2D_AttentionSkip,
    "M3":  UNet3D_Separable,
    "M3a": UNet2D_TemporalAttention,
}

# Identifiers used in the original experiment logs and results files.
LEGACY_IDS = {
    "E1_baseline": "M1",
    "E2a_no_skip": "M2",
    "E2b_attention_skip": "M2a",
    "E3a_3d_separable": "M3",
    "E3b_temporal_attn": "M3a",
}


def build_model(model_id, in_channels, out_channels=1):
    """Build a model by paper label (M1, M2, M2a, M3, M3a) or legacy ID."""
    model_id = LEGACY_IDS.get(model_id, model_id)
    return MODEL_REGISTRY[model_id](in_channels=in_channels, out_channels=out_channels)

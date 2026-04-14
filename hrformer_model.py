"""
HRFormer 기반 Thermal → Pseudo-RGB Image Translation 모델
이승현 외(2023) 구조 참조, RTX 4070 Laptop 8GB 최적화 경량 구현

구조:
  Generator: HRFormer Encoder + Multi-scale Decoder (Pix2Pix 방식)
  Discriminator: PatchGAN 70x70
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 기본 빌딩 블록 ──────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class HRFormerBlock(nn.Module):
    """
    HRFormer의 핵심: Window Self-Attention (7x7 window 단위 처리)
    전체 feature map을 window로 분할 → 메모리 효율적
    """
    def __init__(self, dim, num_heads=4, window_size=7):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        ws = self.window_size

        # 패딩: window_size의 배수로 맞춤
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, Hp, Wp = x.shape

        # (B, C, Hp, Wp) → window 분할 → (num_windows*B, ws*ws, C)
        x_win = x.reshape(B, C, Hp // ws, ws, Wp // ws, ws)
        x_win = x_win.permute(0, 2, 4, 3, 5, 1)           # (B, nH, nW, ws, ws, C)
        x_win = x_win.reshape(-1, ws * ws, C)              # (B*nH*nW, ws*ws, C)

        # Self-Attention (window 단위)
        x_win = x_win + self.attn(self.norm1(x_win))
        x_win = x_win + self.ffn(self.norm2(x_win))

        # window 병합 → (B, C, Hp, Wp)
        nH, nW = Hp // ws, Wp // ws
        x_win = x_win.reshape(B, nH, nW, ws, ws, C)
        x_win = x_win.permute(0, 5, 1, 3, 2, 4)           # (B, C, nH, ws, nW, ws)
        x = x_win.reshape(B, C, Hp, Wp)

        # 패딩 제거
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :H, :W]
        return x


class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape  # B=num_windows*batch, N=ws*ws, C
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


# ── HRFormer 멀티스케일 Encoder ──────────────────────────────

class HRFormerEncoder(nn.Module):
    """
    4개 스케일 병렬 처리 (HRNet 방식 + Transformer Block)
    채널: 64, 128, 256, 512
    """
    def __init__(self, in_ch=3):
        super().__init__()
        # 초기 다운샘플
        self.stem = nn.Sequential(
            ConvBnRelu(in_ch, 64, 3, 1, 1),
            ConvBnRelu(64, 64, 3, 1, 1),
        )

        # 스케일 1: 원본 해상도 (64ch)
        self.branch1 = nn.Sequential(
            HRFormerBlock(64, num_heads=4),
            ConvBnRelu(64, 64),
        )

        # 스케일 2: 1/2 해상도 (128ch)
        self.down1_2 = ConvBnRelu(64, 128, 3, 2, 1)
        self.branch2 = nn.Sequential(
            HRFormerBlock(128, num_heads=4),
            ConvBnRelu(128, 128),
        )

        # 스케일 3: 1/4 해상도 (256ch)
        self.down2_3 = ConvBnRelu(128, 256, 3, 2, 1)
        self.branch3 = nn.Sequential(
            HRFormerBlock(256, num_heads=8),
            ConvBnRelu(256, 256),
        )

        # 스케일 4: 1/8 해상도 (512ch)
        self.down3_4 = ConvBnRelu(256, 512, 3, 2, 1)
        self.branch4 = nn.Sequential(
            ConvBnRelu(512, 512),
            ConvBnRelu(512, 512),
        )

        # 교환 모듈: 스케일 간 정보 융합
        self.fuse12 = ConvBnRelu(128, 64, 1, 1, 0)
        self.fuse21 = ConvBnRelu(64, 128, 3, 2, 1)
        self.fuse23 = ConvBnRelu(256, 128, 1, 1, 0)
        self.fuse32 = ConvBnRelu(128, 256, 3, 2, 1)

    def forward(self, x):
        s1 = self.stem(x)                          # [B, 64, H, W]

        f1 = self.branch1(s1)                      # [B, 64, H, W]
        f2 = self.branch2(self.down1_2(s1))        # [B, 128, H/2, W/2]
        f3 = self.branch3(self.down2_3(f2))        # [B, 256, H/4, W/4]
        f4 = self.branch4(self.down3_4(f3))        # [B, 512, H/8, W/8]

        # 스케일 간 융합
        f1 = f1 + F.interpolate(self.fuse12(f2), size=f1.shape[2:], mode='bilinear', align_corners=False)
        f2 = f2 + self.fuse21(f1) + F.interpolate(self.fuse23(f3), size=f2.shape[2:], mode='bilinear', align_corners=False)

        return f1, f2, f3, f4  # 멀티스케일 특징맵


# ── 멀티스케일 Decoder ───────────────────────────────────────

class MultiScaleDecoder(nn.Module):
    def __init__(self, out_ch=3):
        super().__init__()
        # 업샘플링 블록 (skip connection 포함)
        self.up4_3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBnRelu(512, 256),
        )
        self.conv3 = ConvBnRelu(512, 256)  # 256(up) + 256(skip)

        self.up3_2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBnRelu(256, 128),
        )
        self.conv2 = ConvBnRelu(256, 128)  # 128(up) + 128(skip)

        self.up2_1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBnRelu(128, 64),
        )
        self.conv1 = ConvBnRelu(128, 64)   # 64(up) + 64(skip)

        self.out_conv = nn.Sequential(
            ConvBnRelu(64, 32),
            nn.Conv2d(32, out_ch, 1),
            nn.Tanh(),  # 출력: [-1, 1]
        )

    def forward(self, f1, f2, f3, f4):
        x = self.up4_3(f4)
        x = self.conv3(torch.cat([x, f3], dim=1))

        x = self.up3_2(x)
        x = self.conv2(torch.cat([x, f2], dim=1))

        x = self.up2_1(x)
        x = self.conv1(torch.cat([x, f1], dim=1))

        return self.out_conv(x)


# ── Generator (HRFormer Encoder + MultiScale Decoder) ───────

class HRFormerGenerator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super().__init__()
        self.encoder = HRFormerEncoder(in_ch)
        self.decoder = MultiScaleDecoder(out_ch)

    def forward(self, x):
        f1, f2, f3, f4 = self.encoder(x)
        return self.decoder(f1, f2, f3, f4)


# ── PatchGAN Discriminator (70x70) ──────────────────────────

class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_ch=6):  # thermal(3) + fake/real RGB(3)
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, 1, 1),  # 패치별 진위 판별
        )

    def forward(self, thermal, rgb):
        x = torch.cat([thermal, rgb], dim=1)
        return self.model(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = HRFormerGenerator().to(device)
    D = PatchGANDiscriminator().to(device)
    x = torch.randn(1, 3, 512, 640).to(device)
    out = G(x)
    print(f"Generator 출력: {out.shape}")   # [1, 3, 512, 640]
    d_out = D(x, out)
    print(f"Discriminator 출력: {d_out.shape}")
    total = sum(p.numel() for p in G.parameters()) / 1e6
    print(f"Generator 파라미터: {total:.1f}M")

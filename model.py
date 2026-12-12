from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.conv2(self.conv1(x)))


class Downsample(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(ConvNormAct(in_channels, out_channels, kernel_size=3, stride=2))


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.reshape(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, c)


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int, batch: int) -> torch.Tensor:
    c = windows.shape[-1]
    x = windows.reshape(batch, h // window_size, w // window_size, window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(batch, h, w, c)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 8, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} 必须能被 num_heads={num_heads} 整除")
        self.dim, self.num_heads, self.window_size = dim, num_heads, window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

        table_size = (2 * window_size - 1) ** 2
        self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, num_heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        coords_flat = coords.flatten(1)
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative.sum(-1), persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_windows, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = (q * self.scale) @ k.transpose(-2, -1)
        relative_bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        relative_bias = relative_bias.view(tokens, tokens, self.num_heads).permute(2, 0, 1)
        attention = attention + relative_bias.unsqueeze(0)
        if mask is not None:
            num_windows = mask.shape[0]
            attention = attention.view(batch_windows // num_windows, num_windows, self.num_heads, tokens, tokens)
            attention = attention + mask.unsqueeze(0).unsqueeze(2)
            attention = attention.view(-1, self.num_heads, tokens, tokens)
        attention = self.attn_drop(attention.softmax(dim=-1))
        output = (attention @ v).transpose(1, 2).reshape(batch_windows, tokens, channels)
        return self.proj_drop(self.proj(output))


class SwinBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, window_size: int = 8, shift_size: int = 0, mlp_ratio: float = 4.0
    ):
        super().__init__()
        self.dim, self.window_size, self.shift_size = dim, window_size, shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attention = WindowAttention(dim, num_heads, window_size)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, dim))

    def _attention_mask(self, hp: int, wp: int, device: torch.device) -> torch.Tensor | None:
        if self.shift_size == 0:
            return None
        mask = torch.zeros((1, hp, wp, 1), device=device)
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        value = 0
        for hs in h_slices:
            for ws in w_slices:
                mask[:, hs, ws, :] = value
                value += 1
        windows = window_partition(mask, self.window_size).squeeze(-1)
        difference = windows.unsqueeze(1) - windows.unsqueeze(2)
        return difference.masked_fill(difference != 0, -100.0).masked_fill(difference == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        shortcut = x.permute(0, 2, 3, 1)
        value = self.norm1(shortcut)
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        value = F.pad(value, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        if self.shift_size:
            value = torch.roll(value, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        windows = window_partition(value, self.window_size)
        windows = self.attention(windows, self._attention_mask(hp, wp, value.device))
        value = window_reverse(windows, self.window_size, hp, wp, b)
        if self.shift_size:
            value = torch.roll(value, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        value = value[:, :h, :w, :]
        value = shortcut + value
        value = value + self.mlp(self.norm2(value))
        return value.permute(0, 3, 1, 2).contiguous()


class SwinStage(nn.Sequential):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 8):
        blocks = [
            SwinBlock(dim, num_heads, window_size, shift_size=0 if i % 2 == 0 else window_size // 2)
            for i in range(depth)
        ]
        super().__init__(*blocks)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.reduce = ConvNormAct(in_channels + skip_channels, out_channels)
        self.refine = ResidualConvBlock(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.reduce(torch.cat([x, skip], dim=1)))


class TCASGenerator(nn.Module):

    def __init__(self, num_classes: int = 4, base_channels: int = 64, window_size: int = 8):
        super().__init__()
        b = base_channels
        self.num_classes, self.base_channels, self.window_size = num_classes, base_channels, window_size
        self.stem = ConvNormAct(3, b)
        self.encoder1 = nn.Sequential(ResidualConvBlock(b), ResidualConvBlock(b))
        self.down1 = Downsample(b, 2 * b)
        self.encoder2 = nn.Sequential(ResidualConvBlock(2 * b), ResidualConvBlock(2 * b))
        self.down2 = Downsample(2 * b, 3 * b)
        self.encoder3 = SwinStage(3 * b, depth=2, num_heads=6, window_size=window_size)
        self.down3 = Downsample(3 * b, 4 * b)
        self.encoder4 = SwinStage(4 * b, depth=2, num_heads=8, window_size=window_size)
        self.down4 = Downsample(4 * b, 6 * b)
        self.bottleneck = SwinStage(6 * b, depth=2, num_heads=8, window_size=window_size)

        self.decoder4 = UpBlock(6 * b, 4 * b, 4 * b)
        self.decoder3 = UpBlock(4 * b, 3 * b, 3 * b)
        self.decoder2 = UpBlock(3 * b, 2 * b, 2 * b)
        self.decoder1 = UpBlock(2 * b, b, b)
        self.segmentation_head = nn.Conv2d(b, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.encoder1(self.stem(x))
        s2 = self.encoder2(self.down1(s1))
        s3 = self.encoder3(self.down2(s2))
        s4 = self.encoder4(self.down3(s3))
        x = self.bottleneck(self.down4(s4))
        x = self.decoder4(x, s4)
        x = self.decoder3(x, s3)
        x = self.decoder2(x, s2)
        x = self.decoder1(x, s1)
        return self.segmentation_head(x)

    def architecture_config(self) -> dict[str, int]:
        return {"num_classes": self.num_classes, "base_channels": self.base_channels, "window_size": self.window_size}


class OutputSpaceDiscriminator(nn.Module):

    def __init__(self, in_channels: int = 4, base_channels: int = 64, dropout: float = 0.2):
        super().__init__()
        channels = [in_channels, base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        layers: list[nn.Module] = []
        for i in range(4):
            layers.append(nn.Conv2d(channels[i], channels[i + 1], kernel_size=4, stride=2, padding=1))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Dropout2d(dropout))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Conv2d(channels[-1], 1, kernel_size=4, stride=1, padding=1)

    def forward(self, probability_map: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(probability_map))


def build_generator(num_classes: int = 4, base_channels: int = 64, window_size: int = 8) -> TCASGenerator:
    return TCASGenerator(num_classes=num_classes, base_channels=base_channels, window_size=window_size)


if __name__ == "__main__":
    model = build_generator(base_channels=16)
    discriminator = OutputSpaceDiscriminator(base_channels=16)
    sample = torch.randn(1, 3, 256, 256)
    logits = model(sample)
    print("generator:", tuple(logits.shape), "discriminator:", tuple(discriminator(logits.softmax(1)).shape))

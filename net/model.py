"""GroDePrompt core model definition.

This file contains the finalized single-model implementation used by training:
`GroDePrompt_model`. Supporting layers are kept only when they are required by
the forward path of this model.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_
from torch.nn.init import _calculate_fan_in_and_fan_out

from net.visual_prompting import RETFoundPromptFusion


class RLN(nn.Module):
    def __init__(self, dim, eps=1e-5, detach_grad=False):
        super().__init__()
        self.eps = eps
        self.detach_grad = detach_grad
        self.weight = nn.Parameter(torch.ones((1, dim, 1, 1)))
        self.bias = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.meta1 = nn.Conv2d(1, dim, 1)
        self.meta2 = nn.Conv2d(1, dim, 1)
        trunc_normal_(self.meta1.weight, std=0.02)
        nn.init.constant_(self.meta1.bias, 1)
        trunc_normal_(self.meta2.weight, std=0.02)
        nn.init.constant_(self.meta2.bias, 0)

    def forward(self, x):
        mean = torch.mean(x, dim=(1, 2, 3), keepdim=True)
        std = torch.sqrt((x - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + self.eps)
        normalized = (x - mean) / std
        if self.detach_grad:
            rescale, rebias = self.meta1(std.detach()), self.meta2(mean.detach())
        else:
            rescale, rebias = self.meta1(std), self.meta2(mean)
        out = normalized * self.weight + self.bias
        return out, rescale, rebias


class Mlp(nn.Module):
    def __init__(self, network_depth, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.network_depth = network_depth
        self.mlp = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1),
            nn.ReLU(True),
            nn.Conv2d(hidden_features, out_features, 1),
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            gain = (8 * self.network_depth) ** (-1 / 4)
            fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.mlp(x)


def window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size**2, c)
    return windows


def window_reverse(windows, window_size, h, w):
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


def get_relative_positions(window_size):
    coords_h = torch.arange(window_size)
    coords_w = torch.arange(window_size)
    coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
    coords_flatten = torch.flatten(coords, 1)
    relative_positions = coords_flatten[:, :, None] - coords_flatten[:, None, :]
    relative_positions = relative_positions.permute(1, 2, 0).contiguous()
    return torch.sign(relative_positions) * torch.log(1.0 + relative_positions.abs())


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        relative_positions = get_relative_positions(self.window_size)
        self.register_buffer("relative_positions", relative_positions)
        self.meta = nn.Sequential(
            nn.Linear(2, 256, bias=True),
            nn.ReLU(True),
            nn.Linear(256, num_heads, bias=True),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv):
        b, n, _ = qkv.shape
        qkv = qkv.reshape(b, n, 3, self.num_heads, self.dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        relative_position_bias = self.meta(self.relative_positions)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)
        attn = self.softmax(attn)
        return (attn @ v).transpose(1, 2).reshape(b, n, self.dim)


class Attention(nn.Module):
    def __init__(self, network_depth, dim, num_heads, window_size, shift_size, use_attn=False, conv_type=None):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.network_depth = network_depth
        self.use_attn = use_attn
        self.conv_type = conv_type

        if self.conv_type == "Conv":
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode="reflect"),
                nn.ReLU(True),
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, padding_mode="reflect"),
            )
        if self.conv_type == "DWConv":
            self.conv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, padding_mode="reflect")

        if self.conv_type == "DWConv" or self.use_attn:
            self.v = nn.Conv2d(dim, dim, 1)
            self.proj = nn.Conv2d(dim, dim, 1)

        if self.use_attn:
            self.qk = nn.Conv2d(dim, dim * 2, 1)
            self.attn = WindowAttention(dim, window_size, num_heads)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            w_shape = m.weight.shape
            if w_shape[0] == self.dim * 2:
                fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
                std = math.sqrt(2.0 / float(fan_in + fan_out))
                trunc_normal_(m.weight, std=std)
            else:
                gain = (8 * self.network_depth) ** (-1 / 4)
                fan_in, fan_out = _calculate_fan_in_and_fan_out(m.weight)
                std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
                trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_size(self, x, shift=False):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        if shift:
            x = F.pad(
                x,
                (
                    self.shift_size,
                    (self.window_size - self.shift_size + mod_pad_w) % self.window_size,
                    self.shift_size,
                    (self.window_size - self.shift_size + mod_pad_h) % self.window_size,
                ),
                mode="reflect",
            )
        else:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        return x

    def forward(self, x):
        b, _, h, w = x.shape
        if self.conv_type == "DWConv" or self.use_attn:
            v = self.v(x)
        if self.use_attn:
            qk = self.qk(x)
            qkv = torch.cat([qk, v], dim=1)
            shifted_qkv = self.check_size(qkv, self.shift_size > 0)
            ht, wt = shifted_qkv.shape[2:]
            shifted_qkv = shifted_qkv.permute(0, 2, 3, 1)
            qkv_windows = window_partition(shifted_qkv, self.window_size)
            attn_windows = self.attn(qkv_windows)
            shifted_out = window_reverse(attn_windows, self.window_size, ht, wt)
            out = shifted_out[:, self.shift_size : (self.shift_size + h), self.shift_size : (self.shift_size + w), :]
            attn_out = out.permute(0, 3, 1, 2)
            if self.conv_type in ["Conv", "DWConv"]:
                conv_out = self.conv(v)
                out = self.proj(conv_out + attn_out)
            else:
                out = self.proj(attn_out)
        else:
            if self.conv_type == "Conv":
                out = self.conv(x)
            elif self.conv_type == "DWConv":
                out = self.proj(self.conv(v))
        return out


class TransformerBlock(nn.Module):
    def __init__(
        self,
        network_depth,
        dim,
        num_heads,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        mlp_norm=False,
        window_size=8,
        shift_size=0,
        use_attn=True,
        conv_type=None,
    ):
        super().__init__()
        self.use_attn = use_attn
        self.mlp_norm = mlp_norm
        self.norm1 = norm_layer(dim) if use_attn else nn.Identity()
        self.attn = Attention(
            network_depth, dim, num_heads=num_heads, window_size=window_size, shift_size=shift_size, use_attn=use_attn, conv_type=conv_type
        )
        self.norm2 = norm_layer(dim) if use_attn and mlp_norm else nn.Identity()
        self.mlp = Mlp(network_depth, dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x):
        identity = x
        if self.use_attn:
            x, rescale, rebias = self.norm1(x)
        x = self.attn(x)
        if self.use_attn:
            x = x * rescale + rebias
        x = identity + x
        identity = x
        if self.use_attn and self.mlp_norm:
            x, rescale, rebias = self.norm2(x)
        x = self.mlp(x)
        if self.use_attn and self.mlp_norm:
            x = x * rescale + rebias
        return identity + x


class BasicLayer(nn.Module):
    def __init__(
        self,
        network_depth,
        dim,
        depth,
        num_heads,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        window_size=8,
        attn_ratio=0.0,
        attn_loc="last",
        conv_type=None,
    ):
        super().__init__()
        attn_depth = attn_ratio * depth
        if attn_loc == "last":
            use_attns = [i >= depth - attn_depth for i in range(depth)]
        elif attn_loc == "first":
            use_attns = [i < attn_depth for i in range(depth)]
        else:
            use_attns = [i >= (depth - attn_depth) // 2 and i < (depth + attn_depth) // 2 for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    network_depth=network_depth,
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    norm_layer=norm_layer,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    use_attn=use_attns[i],
                    conv_type=conv_type,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class PromptPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(256, 320, kernel_size=1))
        self.stage2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(320, 128, kernel_size=1))
        self.stage3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(128, 64, kernel_size=1))

    def forward(self, c_visual):
        dec3 = self.stage1(c_visual)
        dec2 = self.stage2(dec3)
        dec1 = self.stage3(dec2)
        return dec3, dec2, dec1


def concat_with_resize(x, y):
    if x.shape[2:] != y.shape[2:]:
        y = F.interpolate(y, size=x.shape[2:], mode="bilinear", align_corners=False)
    return x, y


class AttentionalConcatFusion(nn.Module):
    def __init__(self, in_channels_list, reduction=8):
        super().__init__()
        total_channels = sum(in_channels_list)
        mid_channels = max(total_channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_attention = nn.Sequential(
            nn.Conv2d(total_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, total_channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2):
        cat_feats = torch.cat([x1, x2], dim=1)
        scores = self.channel_attention(self.avg_pool(cat_feats))
        return cat_feats * scores


class GroDePrompt_model(nn.Module):
    """Main restoration network used by GroDePrompt.

    The network follows an encoder-latent-decoder layout with visual prompt
    features fused at three decoder stages.
    """

    def __init__(
        self,
        inp_channels=3,
        out_channels=4,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        heads=[1, 2, 4, 8],
        bias=False,
        attn_ratio=[1 / 4, 1 / 2, 1 / 2, 3 / 4, 0, 0, 0],
        conv_type=["DWConv", "DWConv", "DWConv", "DWConv", "DWConv", "DWConv", "DWConv"],
        mlp_ratios=[2.0, 4.0, 4.0, 4.0, 2.0, 2.0, 2.0],
        norm_layer=[RLN, RLN, RLN, RLN, RLN, RLN, RLN],
        window_size=8,
        prompt_path=None,
        retfound_path=None,
    ):
        super().__init__()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        prompt_path = prompt_path or os.path.join(project_root, "prompt_pool", "prompt.pt")
        retfound_path = retfound_path or os.path.join(project_root, "weights", "RETFound_mae_natureCFP.pth")
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.patch_size = 16
        self.prompt_pyramid = PromptPyramid()
        self.visual_prompt_module = RETFoundPromptFusion(prompt_pool_path=prompt_path, retfound_path=retfound_path)

        self.encoder_level1_dehaze = BasicLayer(sum(num_blocks), dim, num_blocks[0], heads[0], mlp_ratios[0], norm_layer[0], window_size, attn_ratio[0], "last", conv_type[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1), num_blocks[1], heads[1], mlp_ratios[1], norm_layer[1], window_size, attn_ratio[1], "last", conv_type[1])
        self.down2_3 = Downsample(int(dim * 2**1))
        self.encoder_level3_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**2), num_blocks[2], heads[2], mlp_ratios[2], norm_layer[2], window_size, attn_ratio[2], "last", conv_type[2])
        self.down3_4 = Downsample(int(dim * 2**2))
        self.latent_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**3), num_blocks[3], heads[3], mlp_ratios[3], norm_layer[3], window_size, attn_ratio[3], "last", conv_type[3])
        self.up4_3 = Upsample(int(dim * 2**2))
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2**1) + 192, int(dim * 2**2), kernel_size=1, bias=bias)
        self.noise_level3_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**2) + 512, 1, heads[2], mlp_ratios[4], norm_layer[4], window_size, attn_ratio[4], "last", conv_type[4])
        self.reduce_noise_level3 = nn.Conv2d(int(dim * 2**2) + 512, int(dim * 2**2), kernel_size=1, bias=bias)
        self.decoder_level3_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**2), num_blocks[2], heads[2], mlp_ratios[4], norm_layer[4], window_size, attn_ratio[4], "last", conv_type[4])
        self.up3_2 = Upsample(int(dim * 2**2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2**2), int(dim * 2**1), kernel_size=1, bias=bias)
        self.noise_level2_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1) + 224, 1, heads[2], mlp_ratios[4], norm_layer[4], window_size, attn_ratio[4], "last", conv_type[4])
        self.reduce_noise_level2 = nn.Conv2d(int(dim * 2**1) + 224, int(dim * 2**2), kernel_size=1, bias=bias)
        self.decoder_level2_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1), num_blocks[1], heads[1], mlp_ratios[5], norm_layer[5], window_size, attn_ratio[5], "last", conv_type[5])
        self.up2_1 = Upsample(int(dim * 2**1))
        self.noise_level1_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1) + 64, 1, heads[2], mlp_ratios[4], norm_layer[4], window_size, attn_ratio[4], "last", conv_type[4])
        self.reduce_noise_level1 = nn.Conv2d(int(dim * 2**1) + 64, int(dim * 2**1), kernel_size=1, bias=bias)
        self.decoder_level1_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1), num_blocks[0], heads[0], mlp_ratios[6], norm_layer[6], window_size, attn_ratio[6], "last", conv_type[6])
        self.refinement_dehaze = BasicLayer(sum(num_blocks), int(dim * 2**1), 4, heads[0], mlp_ratios[6], norm_layer[6], window_size, attn_ratio[6], "last", conv_type[6])
        self.output = nn.Conv2d(int(dim * 2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        self.fusion3 = AttentionalConcatFusion([384, 320])
        self.fusion2 = AttentionalConcatFusion([192, 128])
        self.fusion1 = AttentionalConcatFusion([96, 64])

    def check_image_size(self, x):
        # Pad to multiples of patch_size so down/up-sampling stays aligned.
        _, _, h, w = x.size()
        mod_pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        mod_pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")

    def forward_features(self, inp_img):
        # inp_img: [B, 3, H, W]
        c_visual = self.visual_prompt_module(inp_img)
        # c_visual: [B, 256, H/16, W/16] (typically [B, 256, 32, 32] for 512 input)
        dec3_param, dec2_param, dec1_param = self.prompt_pyramid(c_visual)
        # dec3_param: [B, 320, H/8,  W/8]
        # dec2_param: [B, 128, H/4,  W/4]
        # dec1_param: [B,  64, H/2,  W/2]

        inp_enc_level1 = self.patch_embed(inp_img)
        # inp_enc_level1: [B,  48, H,   W]
        out_enc_level1 = self.encoder_level1_dehaze(inp_enc_level1)
        # out_enc_level1: [B,  48, H,   W]
        inp_enc_level2 = self.down1_2(out_enc_level1)
        # inp_enc_level2: [B,  96, H/2, W/2]
        out_enc_level2 = self.encoder_level2_dehaze(inp_enc_level2)
        # out_enc_level2: [B,  96, H/2, W/2]
        inp_enc_level3 = self.down2_3(out_enc_level2)
        # inp_enc_level3: [B, 192, H/4, W/4]
        out_enc_level3 = self.encoder_level3_dehaze(inp_enc_level3)
        # out_enc_level3: [B, 192, H/4, W/4]
        inp_enc_level4 = self.down3_4(out_enc_level3)
        # inp_enc_level4: [B, 384, H/8, W/8]
        latent = self.latent_dehaze(inp_enc_level4)
        # latent: [B, 384, H/8, W/8]

        latent, dec3_param = concat_with_resize(latent, dec3_param)
        # fusion3 input channels: 384 + 320 -> 704
        latent = self.fusion3(latent, dec3_param)
        latent = self.noise_level3_dehaze(latent)
        latent = self.reduce_noise_level3(latent)
        # latent back to [B, 384, H/8, W/8]

        inp_dec_level3 = self.up4_3(latent)
        # inp_dec_level3: [B, 192, H/4, W/4]
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        # cat -> [B, 384, H/4, W/4]
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        # reduced -> [B, 192, H/4, W/4]
        out_dec_level3 = self.decoder_level3_dehaze(inp_dec_level3)
        # out_dec_level3: [B, 192, H/4, W/4]

        out_dec_level3, dec2_param = concat_with_resize(out_dec_level3, dec2_param)
        # fusion2 input channels: 192 + 128 -> 320
        out_dec_level3 = self.fusion2(out_dec_level3, dec2_param)
        out_dec_level3 = self.noise_level2_dehaze(out_dec_level3)
        out_dec_level3 = self.reduce_noise_level2(out_dec_level3)
        # out_dec_level3 -> [B, 192, H/4, W/4]

        inp_dec_level2 = self.up3_2(out_dec_level3)
        # inp_dec_level2: [B, 96, H/2, W/2]
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        # cat -> [B, 192, H/2, W/2]
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        # reduced -> [B, 96, H/2, W/2]
        out_dec_level2 = self.decoder_level2_dehaze(inp_dec_level2)
        # out_dec_level2: [B, 96, H/2, W/2]

        out_dec_level2, dec1_param = concat_with_resize(out_dec_level2, dec1_param)
        # fusion1 input channels: 96 + 64 -> 160
        out_dec_level2 = self.fusion1(out_dec_level2, dec1_param)
        out_dec_level2 = self.noise_level1_dehaze(out_dec_level2)
        out_dec_level2 = self.reduce_noise_level1(out_dec_level2)
        # out_dec_level2 -> [B, 96, H/2, W/2]

        inp_dec_level1 = self.up2_1(out_dec_level2)
        # inp_dec_level1: [B, 48, H, W]
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        # cat -> [B, 96, H, W]
        out_dec_level1 = self.decoder_level1_dehaze(inp_dec_level1)
        # out_dec_level1: [B, 96, H, W]
        out_dec_level1 = self.refinement_dehaze(out_dec_level1)
        # refined: [B, 96, H, W]
        out_dec_level1 = self.output(out_dec_level1)
        # output head: [B, 4, H, W] -> split into K:[B,1,H,W], B:[B,3,H,W]
        return out_dec_level1, c_visual

    def forward(self, x):
        # x: [B, 3, H, W]
        h, w = x.shape[2:]
        x = self.check_image_size(x)
        feat, c_visual = self.forward_features(x)
        k, b = torch.split(feat, (1, 3), dim=1)
        # Retinex-style reconstruction branch:
        # restored = K * x - B + x
        x = k * x - b + x
        x = x[:, :, :h, :w]
        # return image: [B, 3, H, W], prompt feature: [B, 256, H/16, W/16]
        return x, c_visual

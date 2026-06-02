## PromptIR: Prompting for All-in-One Blind Image Restoration
## Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, and Fahad Shahbaz Khan
## https://arxiv.org/abs/2306.13090


import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers

from einops import rearrange
from net.dehazeformer import BasicLayer,RLN

from net.visual_prompting import RETFoundPromptFusion
from net.visual_prompting import PromptCfg

# from visual_prompting import ResidualPromptInterface,CLIP_Predictor
# from visual_prompting import PromptCfg,PromptPool,load_prompt_pool

##########################################################################
## Layer Norm

def to_3d(x):
	return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
	return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
	def __init__(self, normalized_shape):
		super(BiasFree_LayerNorm, self).__init__()
		if isinstance(normalized_shape, numbers.Integral):
			normalized_shape = (normalized_shape,)
		normalized_shape = torch.Size(normalized_shape)

		assert len(normalized_shape) == 1

		self.weight = nn.Parameter(torch.ones(normalized_shape))
		self.normalized_shape = normalized_shape

	def forward(self, x):
		sigma = x.var(-1, keepdim=True, unbiased=False)
		return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
	def __init__(self, normalized_shape):
		super(WithBias_LayerNorm, self).__init__()
		if isinstance(normalized_shape, numbers.Integral):
			normalized_shape = (normalized_shape,)
		normalized_shape = torch.Size(normalized_shape)

		assert len(normalized_shape) == 1

		self.weight = nn.Parameter(torch.ones(normalized_shape))
		self.bias = nn.Parameter(torch.zeros(normalized_shape))
		self.normalized_shape = normalized_shape

	def forward(self, x):
		mu = x.mean(-1, keepdim=True)
		sigma = x.var(-1, keepdim=True, unbiased=False)
		return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
	def __init__(self, dim, LayerNorm_type):
		super(LayerNorm, self).__init__()
		if LayerNorm_type =='BiasFree':
			self.body = BiasFree_LayerNorm(dim)
		else:
			self.body = WithBias_LayerNorm(dim)

	def forward(self, x):
		h, w = x.shape[-2:]
		return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
	def __init__(self, dim, ffn_expansion_factor, bias):
		super(FeedForward, self).__init__()

		hidden_features = int(dim*ffn_expansion_factor)

		self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

		self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

		self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

	def forward(self, x):
		x = self.project_in(x)
		x1, x2 = self.dwconv(x).chunk(2, dim=1)
		x = F.gelu(x1) * x2
		x = self.project_out(x)
		return x

##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
	def __init__(self, dim, num_heads, bias):
		super(Attention, self).__init__()
		self.num_heads = num_heads
		self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

		self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
		self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
		self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)



	def forward(self, x):
		b,c,h,w = x.shape

		qkv = self.qkv_dwconv(self.qkv(x))
		q,k,v = qkv.chunk(3, dim=1)

		q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
		k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
		v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

		q = torch.nn.functional.normalize(q, dim=-1)
		k = torch.nn.functional.normalize(k, dim=-1)

		attn = (q @ k.transpose(-2, -1)) * self.temperature
		attn = attn.softmax(dim=-1)

		out = (attn @ v)

		out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

		out = self.project_out(out)
		return out



class resblock(nn.Module):
	def __init__(self, dim):

		super(resblock, self).__init__()
		# self.norm = LayerNorm(dim, LayerNorm_type='BiasFree')

		self.body = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
								  nn.PReLU(),
								  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))

	def forward(self, x):
		res = self.body((x))
		res += x
		return res


##########################################################################
## Resizing modules
class Downsample(nn.Module):
	def __init__(self, n_feat):
		super(Downsample, self).__init__()

		self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
								  nn.PixelUnshuffle(2))

	def forward(self, x):
		return self.body(x)

class Upsample(nn.Module):
	def __init__(self, n_feat):
		super(Upsample, self).__init__()

		self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
								  nn.PixelShuffle(2))

	def forward(self, x):
		return self.body(x)


##########################################################################
## Transformer Block
class TransformerBlock(nn.Module):
	def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
		super(TransformerBlock, self).__init__()

		self.norm1 = LayerNorm(dim, LayerNorm_type)
		self.attn = Attention(dim, num_heads, bias)
		self.norm2 = LayerNorm(dim, LayerNorm_type)
		self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

	def forward(self, x):
		x = x + self.attn(self.norm1(x))
		x = x + self.ffn(self.norm2(x))

		return x



##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
	def __init__(self, in_c=3, embed_dim=48, bias=False):
		super(OverlapPatchEmbed, self).__init__()

		self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

	def forward(self, x):
		x = self.proj(x)

		return x




##########################################################################
##---------- Prompt Gen Module -----------------------
class PromptGenBlock(nn.Module):
	def __init__(self,prompt_dim=128,prompt_len=5,prompt_size = 96,lin_dim = 192):
		super(PromptGenBlock,self).__init__()
		self.prompt_param = nn.Parameter(torch.rand(1,prompt_len,prompt_dim,prompt_size,prompt_size))
		self.linear_layer = nn.Linear(lin_dim,prompt_len)
		self.conv3x3 = nn.Conv2d(prompt_dim,prompt_dim,kernel_size=3,stride=1,padding=1,bias=False)


	def forward(self,x):
		B,C,H,W = x.shape
		emb = x.mean(dim=(-2,-1))
		prompt_weights = F.softmax(self.linear_layer(emb),dim=1)
		prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
		prompt = torch.sum(prompt,dim=1)
		prompt = F.interpolate(prompt,(H,W),mode="bilinear")
		prompt = self.conv3x3(prompt)

		return prompt


class PromptPyramid(nn.Module):
	"""
	根据基础 prompt [B,256,32,32] 逐级生成三个尺度：
	  - dec3_param: [B,320, 64, 64]
	  - dec2_param: [B,128,128,128]
	  - dec1_param: [B, 64,256,256]
	"""
	def __init__(self):
		super().__init__()
		# 32x32 -> 64x64, 256 -> 320
		self.stage1 = nn.Sequential(
			nn.Upsample(scale_factor=2, mode="bilinear"),    # 或 "bilinear", align_corners=False
			nn.Conv2d(256, 320, kernel_size=1)
		)
		# 64x64 -> 128x128, 320 -> 128
		self.stage2 = nn.Sequential(
			nn.Upsample(scale_factor=2, mode="bilinear"),
			nn.Conv2d(320, 128, kernel_size=1)
		)
		# 128x128 -> 256x256, 128 -> 64
		self.stage3 = nn.Sequential(
			nn.Upsample(scale_factor=2, mode="bilinear"),
			nn.Conv2d(128, 64, kernel_size=1)
		)

	def forward(self, c_visual: torch.Tensor):
		"""
		Args:
			c_visual: [B,256,32,32]
		Returns:
			dec3_param: [B,320, 64, 64]
			dec2_param: [B,128,128,128]
			dec1_param: [B, 64,256,256]
		"""
		# 基础尺度：32x32, 256通道
		x_32 = c_visual                       # [B,256,32,32]

		# 32 -> 64, 256 -> 320
		dec3_param = self.stage1(x_32)        # [B,320,64,64]

		# 64 -> 128, 320 -> 128
		dec2_param = self.stage2(dec3_param)  # [B,128,128,128]

		# 128 -> 256, 128 -> 64
		dec1_param = self.stage3(dec2_param)  # [B, 64,256,256]

		return dec3_param, dec2_param, dec1_param

def concat_with_resize(x: torch.Tensor, y: torch.Tensor, dim: int = 1):
	"""
			在 dim 维上拼接两个 4D 张量 [B, C, H, W]。
			如果空间尺寸 (H, W) 不一致，则把 y resize 成 x 的 (H, W)。
			"""
	assert x.dim() == 4 and y.dim() == 4, f"只支持 4D 张量，got {x.shape}, {y.shape}"
	if x.shape[0] != y.shape[0]:
		raise ValueError(f"Batch size 不一致: x={x.shape}, y={y.shape}")

	if x.shape[2:] != y.shape[2:]:
		y = F.interpolate(y, size=x.shape[2:], mode="bilinear", align_corners=False)
	return x,y


class AttentionalConcatFusion(nn.Module):


	def __init__(self, in_channels_list, reduction=8):
		super().__init__()

		# 计算拼接后的总通道数
		self.total_channels = sum(in_channels_list)
		self.output_channels = in_channels_list

		# 保证中间层至少有 4 个通道，防止过窄
		mid_channels = max(self.total_channels // reduction, 4)

		# 1. 全局上下文建模 (Squeeze)
		self.avg_pool = nn.AdaptiveAvgPool2d(1)

		# 2. 通道注意力机制 (Excitation)
		# 使用 1x1 卷积代替全连接层，效果一样但代码更整洁
		self.channel_attention = nn.Sequential(
			nn.Conv2d(self.total_channels, mid_channels, 1, bias=False),
			nn.ReLU(inplace=True),
			nn.Conv2d(mid_channels, self.total_channels, 1, bias=False),
			nn.Sigmoid()  # 输出 0~1 之间的权重
		)

		# 3. (可选) 融合后的特征混合
		# 如果你希望拼接后不仅是加权，还能混合信息，可以打开这个
		# self.fusion_conv = nn.Conv2d(self.total_channels, self.total_channels, 1)

	def forward(self, x1, x2):
		"""
		x1: [B, C1, H, W]
		x2: [B, C2, H, W]
		"""
		# --- Step 1: 物理拼接 ---
		# cat_feats: [B, C1+C2, H, W]
		cat_feats = torch.cat([x1, x2], dim=1)

		# --- Step 2: 计算注意力权重 ---
		# global_vector: [B, C1+C2, 1, 1]
		global_vector = self.avg_pool(cat_feats)

		# attention_scores: [B, C1+C2, 1, 1]
		# 这里的权重是针对拼接后每一个通道的
		attention_scores = self.channel_attention(global_vector)

		# --- Step 3: 动态加权 (Modulation) ---
		# 利用广播机制: [B, C, H, W] * [B, C, 1, 1]
		out = cat_feats * attention_scores

		# 如果需要进一步混合信息，可以在这里加一个 1x1 卷积
		# out = self.fusion_conv(out)

		return out

##########################################################################
##---------- PromptIR -----------------------

class GroDePrompt_model(nn.Module):
	def __init__(self,
		inp_channels=3,
		out_channels=4,
		dim = 48,
		num_blocks = [4,6,6,8],
		num_refinement_blocks = 4,
		heads = [1,2,4,8],
		ffn_expansion_factor = 2.66,
		bias = False,
		LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
		decoder = True,
		prompt_len = 7,
		attn_ratio=[1/4, 1/2, 1/2, 3/4, 0, 0, 0],
		conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv'],
		mlp_ratios=[2., 4., 4., 4., 2., 2., 2.],
		norm_layer=[RLN, RLN, RLN, RLN, RLN, RLN, RLN],
		window_size=8,
		prompt_path=None,
		retfound_path=None,
	):
		super(GroDePrompt_model, self).__init__()
		project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
		prompt_path = prompt_path or os.path.join(project_root, "prompt_pool", "prompt.pt")
		self.prompt_cfg = PromptCfg(base_h=512, base_w=512, weight_mode="sigmoid_norm")
		self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

		self.patch_size = 16
		self.decoder = decoder
		self.prompt_pyramid = PromptPyramid()

		if retfound_path is None:
			self.visual_prompt_module = RETFoundPromptFusion(prompt_pool_path=prompt_path)
		else:
			self.visual_prompt_module = RETFoundPromptFusion(prompt_pool_path=prompt_path, retfound_path=retfound_path)
		# self.reduce_noise_channel_1 = nn.Conv2d(dim + 64,dim,kernel_size=1,bias=bias)
		self.encoder_level1_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=dim, depth=num_blocks[0],
								 num_heads=heads[0], mlp_ratio=mlp_ratios[0],
								 norm_layer=norm_layer[0], window_size=window_size,
								 attn_ratio=attn_ratio[0], attn_loc='last', conv_type=conv_type[0])

		self.down1_2 = Downsample(dim) ## From Level 1 to Level 2

		# self.reduce_noise_channel_2 = nn.Conv2d(int(dim*2**1) + 128,int(dim*2**1),kernel_size=1,bias=bias)
		self.encoder_level2_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1), depth=num_blocks[1],
								 num_heads=heads[1], mlp_ratio=mlp_ratios[1],
								 norm_layer=norm_layer[1], window_size=window_size,
								 attn_ratio=attn_ratio[1], attn_loc='last', conv_type=conv_type[1])

		self.down2_3 = Downsample(int(dim*2**1)) ## From Level 2 to Level 3

		self.reduce_noise_channel_3 = nn.Conv2d(int(dim*2**2) + 256,int(dim*2**2),kernel_size=1,bias=bias)
		self.encoder_level3_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**2), depth=num_blocks[2],
								 num_heads=heads[2], mlp_ratio=mlp_ratios[2],
								 norm_layer=norm_layer[2], window_size=window_size,
								 attn_ratio=attn_ratio[2], attn_loc='last', conv_type=conv_type[2])

		self.down3_4 = Downsample(int(dim*2**2)) ## From Level 3 to Level 4
		self.latent_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**3), depth=num_blocks[3],
								 num_heads=heads[3], mlp_ratio=mlp_ratios[3],
								 norm_layer=norm_layer[3], window_size=window_size,
								 attn_ratio=attn_ratio[3], attn_loc='last', conv_type=conv_type[3])
		self.up4_3 = Upsample(int(dim*2**2)) ## From Level 4 to Level 3
		self.reduce_chan_level3 = nn.Conv2d(int(dim*2**1)+192, int(dim*2**2), kernel_size=1, bias=bias)
		self.noise_level3_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**2)+512, depth=1,
								 num_heads=heads[2], mlp_ratio=mlp_ratios[4],
								 norm_layer=norm_layer[4], window_size=window_size,
								 attn_ratio=attn_ratio[4], attn_loc='last', conv_type=conv_type[4])

		self.reduce_noise_level3 = nn.Conv2d(int(dim*2**2)+512,int(dim*2**2),kernel_size=1,bias=bias)

		self.decoder_level3_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**2), depth=num_blocks[2],
								 num_heads=heads[2], mlp_ratio=mlp_ratios[4],
								 norm_layer=norm_layer[4], window_size=window_size,
								 attn_ratio=attn_ratio[4], attn_loc='last', conv_type=conv_type[4])


		self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
		self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
		self.noise_level2_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1)+ 224, depth=1,
								 num_heads=heads[2], mlp_ratio=mlp_ratios[4],
								 norm_layer=norm_layer[4], window_size=window_size,
								 attn_ratio=attn_ratio[4], attn_loc='last', conv_type=conv_type[4])
		self.reduce_noise_level2 = nn.Conv2d(int(dim*2**1)+224,int(dim*2**2),kernel_size=1,bias=bias)

		self.decoder_level2_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1), depth=num_blocks[1],
								 num_heads=heads[1], mlp_ratio=mlp_ratios[5],
								 norm_layer=norm_layer[5], window_size=window_size,
								 attn_ratio=attn_ratio[5], attn_loc='last', conv_type=conv_type[5])

		self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

		self.noise_level1_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1)+64, depth=1,
								 num_heads=heads[2], mlp_ratio=mlp_ratios[4],
								 norm_layer=norm_layer[4], window_size=window_size,
								 attn_ratio=attn_ratio[4], attn_loc='last', conv_type=conv_type[4])
		self.reduce_noise_level1 = nn.Conv2d(int(dim*2**1)+64,int(dim*2**1),kernel_size=1,bias=bias)

		self.decoder_level1_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1), depth=num_blocks[0],
								 num_heads=heads[0], mlp_ratio=mlp_ratios[6],
								 norm_layer=norm_layer[6], window_size=window_size,
								 attn_ratio=attn_ratio[6], attn_loc='last', conv_type=conv_type[6])

		self.refinement_dehaze = BasicLayer(network_depth=sum(num_blocks), dim=int(dim*2**1), depth=4,
								 num_heads=heads[0], mlp_ratio=mlp_ratios[6],
								 norm_layer=norm_layer[6], window_size=window_size,
								 attn_ratio=attn_ratio[6], attn_loc='last', conv_type=conv_type[6])

		self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
		self.fusion3 = AttentionalConcatFusion([384, 320])
		self.fusion2 = AttentionalConcatFusion([192, 128])
		self.fusion1 = AttentionalConcatFusion([96, 64])



	def check_image_size(self, x):
		# NOTE: for I2I test
		_, _, h, w = x.size()
		mod_pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
		mod_pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
		x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
		return x



	def forward_features(self, inp_img,noise_emb = None):
		# inp_img (B, 3, H, W)
		c_visual = self.visual_prompt_module(inp_img)
		# _,logits = self.classifier(inp_img)
		
		dec3_param,dec2_param,dec1_param = self.prompt_pyramid(c_visual)

		inp_enc_level1 = self.patch_embed(inp_img)

		# inp_enc_level1 (B, 48, H, W)
		out_enc_level1 = self.encoder_level1_dehaze(inp_enc_level1)

		# out_enc_level1 (B, 48, H, W)
		inp_enc_level2 = self.down1_2(out_enc_level1)

		# inp_enc_level2 (B, 96, H/2, W/2)
		out_enc_level2 = self.encoder_level2_dehaze(inp_enc_level2)

		# out_enc_level2 (B, 96, H/2, W/2)
		inp_enc_level3 = self.down2_3(out_enc_level2)

		# inp_enc_level3 (B, 192, H/4, W/4)
		out_enc_level3 = self.encoder_level3_dehaze(inp_enc_level3)

		# out_enc_level3 (B, 192, H/4, W/4)
		inp_enc_level4 = self.down3_4(out_enc_level3)

		# inp_enc_level4 (B, 384, H/8, W/8)
		latent = self.latent_dehaze(inp_enc_level4)

		if self.decoder:
			latent, dec3_param = concat_with_resize(latent, dec3_param)
			latent = self.fusion3(latent, dec3_param)

			# latent (B, 384, H/8, W/8)
			# dec3_param = self.prompt3(latent) # (prompt_dim=320)

			# latent (B, 384, H/8, W/8) dec3_param (B, 320, H/8, W/8)
			# latent = torch.cat([latent, dec3_param], 1)
			# latent (B, 384+320=704, H/8, W/8)
			latent = self.noise_level3_dehaze(latent)
			# latent (B, 704, H/8, W/8)
			latent = self.reduce_noise_level3(latent)
			# latent (B, 384, H/8, W/8)

		inp_dec_level3 = self.up4_3(latent)
		# inp_dec_level3 (B, 192, H/4, W/4) out_enc_level3 (B, 192, H/4, W/4)

		inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)

		# inp_dec_level3 (B, 192+192=384, H/4, W/4)
		inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
		# inp_dec_level3 (B, 192, H/4, W/4)
		out_dec_level3 = self.decoder_level3_dehaze(inp_dec_level3)
		# out_dec_level3 (B, 192, H/4, W/4)

		if self.decoder:
			out_dec_level3, dec2_param = concat_with_resize(out_dec_level3, dec2_param)


			out_dec_level3 = self.fusion2(out_dec_level3, dec2_param)

			# dec2_param = self.prompt2(out_dec_level3)
			# dec2_param (B, 128, H/4, W/4)
			# out_dec_level3 (B, 192, H/4, W/4) dec2_param (B, 128, H/4, W/4)
			# out_dec_level3 = torch.cat([out_dec_level3, dec2_param], 1)
			# out_dec_level3 (B, 192+128=320, H/4, W/4)
			out_dec_level3 = self.noise_level2_dehaze(out_dec_level3)
			# out_dec_level3 (B, 320, H/4, W/4)
			out_dec_level3 = self.reduce_noise_level2(out_dec_level3)
			# out_dec_level3 (B, 192, H/4, W/4)

		inp_dec_level2 = self.up3_2(out_dec_level3)
		# inp_dec_level2 (B, 96, H/2, W/2)
		# inp_dec_level2 (B, 96, H/2, W/2) out_enc_level2 (B, 96, H/2, W/2)
		inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
		# inp_dec_level2 (B, 192, H/2, W/2)
		inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
		# inp_dec_level2 (B, 96, H/2, W/2)
		out_dec_level2 = self.decoder_level2_dehaze(inp_dec_level2)
		# out_dec_level2 (B, 96, H/2, W/2)
		if self.decoder:
			# dec1_param = self.prompt1(out_dec_level2)
			# dec1_param (B, 64, 128, 128)
			# out_dec_level2 (B, 96, H/2, W/2) dec1_param (B, 64, 128, 128)
			out_dec_level2, dec1_param = concat_with_resize(out_dec_level2, dec1_param)


			out_dec_level2 = self.fusion1(out_dec_level2, dec1_param)
			# torch.cat([out_dec_level2, dec1_param], 1)

			# out_dec_level2 (B, 96+96=192, H/2, W/2)
			out_dec_level2 = self.noise_level1_dehaze(out_dec_level2)
			# out_dec_level2 (B, 192, H/2, W/2)
			out_dec_level2 = self.reduce_noise_level1(out_dec_level2)
			# out_dec_level2 (B, 96, H/2, W/2)

		inp_dec_level1 = self.up2_1(out_dec_level2)
		# inp_dec_level1 (B, 48, H, W) out_enc_level1 (B, 48, H, W)
		inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
		# inp_dec_level1 (B, 48+48=96, H, W)

		out_dec_level1 = self.decoder_level1_dehaze(inp_dec_level1)
		# out_dec_level1 (B, 96, H, W)
		out_dec_level1 = self.refinement_dehaze(out_dec_level1)
		# out_dec_level1 (B, 96, H, W)

		out_dec_level1 = self.output(out_dec_level1)
		# out_dec_level1 (B, 3, 256, 256)
		return out_dec_level1,c_visual

	def forward(self, x):
		H, W = x.shape[2:]
		x = self.check_image_size(x)

		feat,c_visual = self.forward_features(x)
		K, B = torch.split(feat, (1, 3), dim=1)

		x = K * x - B + x
		x = x[:, :, :H, :W]
		return x,c_visual


# Backward-compatible alias for the original PromptIR-main training code.
PromptIR_Dehaze = GroDePrompt_model

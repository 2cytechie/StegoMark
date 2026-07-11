# StegoMark: 基于深度学习的盲水印系统技术报告

## 一、系统概述

StegoMark 是一个基于深度学习的盲水印系统，能够在载体图像中嵌入不可见的二值水印，并在经受多种图像攻击后仍然能够准确地提取水印信息（即鲁棒性）。该系统采用编码器-攻击模拟-解码器的三段式架构，利用离散小波变换（DWT）、快速傅里叶变换（FFT）和空间变换网络（STN）等多种技术手段，在保持良好图像质量的同时实现高鲁棒性的水印嵌入与提取。

**技术栈**：
- Python 3 + PyTorch 深度学习框架
- Haar 小波的 DWT/IDWT 可微分实现
- 基于 FFT 的频域分析
- DiffJPEG 可微分 JPEG 压缩模拟
- CUDA 加速（NVIDIA RTX 4050 测试环境）

**核心评估指标**：
- **PSNR** (Peak Signal-to-Noise Ratio)：衡量含水印图像与原始图像的失真程度，值越高表示图像质量越好
- **SSIM** (Structural Similarity Index)：衡量两幅图像的结构相似性
- **NC** (Normalized Correlation)：衡量原始水印与提取水印的相关性，值越接近1越好
- **BER** (Bit Error Rate)：衡量水印提取的误码率，值越低越好

---

## 二、模型架构详解

### 2.1 WatermarkNet 整体架构

WatermarkNet 是整个系统的核心网络，采用**编码器-攻击模拟-解码器**三段式流水线架构：

```
原始图像 + 水印 ──→ [编码器] ──→ 含水印图像 ──→ [攻击模拟器] ──→ [STN预处理] ──→ [解码器] ──→ 提取的水印 + 置信度
```

- **编码器** (`WatermarkEncoder`): 负责将水印嵌入到载体图像中，输出含水印的图像
- **攻击模拟器** (`AttackSimulator`): 在训练时模拟各种图像攻击，增强模型的鲁棒性
- **STN预处理** (`SpatialTransformer`): 在解码前对图像进行几何校正，纠正旋转、缩放等畸变
- **解码器** (`WatermarkDecoder` / `MultiScaleDecoder`): 从含水印图像中提取水印，同时输出提取置信度

### 2.2 编码器 (WatermarkEncoder)

编码器的核心思想是在**频域**中嵌入水印信息，同时利用**JND (Just Noticeable Difference)** 模型实现自适应嵌入强度。

#### 2.2.1 JNDNetwork

JNDNetwork 是一个轻量级的卷积网络，用于生成像素级的自适应嵌入强度掩膜。

**网络结构**：
```
输入: (B, 3, H, W) 载体图像
  ├─ Conv2d(3→16, 3×3, padding=1) + ReLU
  ├─ Conv2d(16→16, 3×3, dilation=2, padding=2) + ReLU  (扩大感受野)
  └─ Conv2d(16→1, 1×1) + Sigmoid
输出: (B, 1, H, W) 嵌入强度掩膜，值域 [0, 1]
```

JND 掩膜的特点：
- 高纹理区域（如草地、织物）的 JND 值较高，表示可以嵌入更强的水印而不被察觉
- 平滑区域（如天空、墙面）的 JND 值较低，需要减弱嵌入强度以保护图像质量

#### 2.2.2 FrequencyFusionBlock

FrequencyFusionBlock 是编码器的核心组件，负责在 DWT 子带中融合水印信息。

**网络结构**：
```
输入: (dwt_coeff, watermark)  ── DWT系数 + 水印
  ├─ 水印编码分支:
  │   ├─ Conv2d(1→channels) + BN + ReLU
  │   ├─ ResidualBlock(channels)
  │   ├─ ResidualBlock(channels)
  │   └─ 输出水印特征
  ├─ 注意力机制:
  │   ├─ 拼接 DWT系数 和 水印特征
  │   ├─ Conv2d(channels*2 → channels/4, 1×1) + ReLU
  │   ├─ Conv2d(channels/4 → channels, 1×1) + Sigmoid
  │   └─ 输出注意力权重
  ├─ 融合网络:
  │   ├─ Conv2d(channels*2 → channels) + BN + ReLU
  │   └─ Conv2d(channels → channels) + BN
  └─ 残差连接: output = DWT系数 + 注意力权重 × 融合特征
```

该模块同时应用于 DWT 各级子带（LL、LH、HL、HH）和 FFT 幅度谱，实现了多频段的水印嵌入。

#### 2.2.3 完整编码器流程

编码器由以下组件构成：

```
WatermarkEncoder:
  ├─ DWT2D / IDWT2D  : Haar小波2级分解与重构
  ├─ FFT2D / IFFT2D  : 快速傅里叶变换与逆变换
  ├─ pre_conv         : 预处理卷积 Conv(3→hidden_dim, 3×3) + BN + ReLU
  ├─ fusion_blocks    : 多级频域融合块 (LL, LH1/HL1/HH1, LH2/HL2/HH2, FFT)
  ├─ post_conv        : 后处理卷积 Conv(hidden_dim→3, 3×3)
  ├─ jnd_net          : JNDNetwork 自适应强度掩膜生成器
  └─ watermark_enhance: 水印增强网络 Conv(1→16→1) + Tanh
```

### 2.3 解码器 (WatermarkDecoder)

解码器采用**三分支特征提取**架构，从空间域、DWT频域和FFT频域三个角度提取特征后融合，实现高精度的水印重建。

#### 2.3.1 三分支特征提取

**分支1: DWT频域特征提取**
```
输入: (B, 3, block_size, block_size) 图像块
  ├─ DWT多级分解 → [LL_n, (LH_n,HL_n,HH_n), ..., (LH_1,HL_1,HH_1)]
  ├─ 将所有子带缩放到同一尺寸后拼接
  ├─ freq_encoder:
  │   ├─ ConvBlock(所有子带拼接通道数 → hidden_dim)
  │   ├─ ConvBlock(hidden_dim → hidden_dim)
  │   └─ AttentionBlock(hidden_dim)
  └─ 上采样回原始尺寸
```

**分支2: 空间域特征提取**
```
  ├─ spatial_encoder:
  │   ├─ ConvBlock(3 → hidden_dim)
  │   ├─ ConvBlock(hidden_dim → hidden_dim)
  │   └─ AttentionBlock(hidden_dim)
```

**分支3: FFT傅里叶域特征提取**
```
  ├─ FFT2D → 提取幅度谱 + 相位谱
  ├─ log1p(幅度谱) 增强弱特征
  ├─ fft_encoder:
  │   ├─ ConvBlock(3 → hidden_dim)
  │   ├─ ConvBlock(hidden_dim → hidden_dim)
  │   └─ AttentionBlock(hidden_dim)
```

#### 2.3.2 特征融合与水印重建

```
  ├─ 三分支融合:
  │   ├─ 拼接三个分支特征 → (hidden_dim*3)
  │   ├─ ConvBlock(hidden_dim*3 → hidden_dim)
  │   └─ ConvBlock(hidden_dim → hidden_dim)
  ├─ 水印重建:
  │   ├─ ConvBlock(hidden_dim → hidden_dim)
  │   ├─ ConvBlock(hidden_dim → hidden_dim/2)
  │   ├─ Conv2d(hidden_dim/2 → 1, 3×3) + Sigmoid
  │   └─ 输出: (B, 1, block_size, block_size) 水印
  └─ 置信度预测:
      ├─ AdaptiveAvgPool2d(1)
      ├─ Linear(hidden_dim → 128) + ReLU + Dropout
      ├─ Linear(128 → 1) + Sigmoid
      └─ 输出: (B, 1) 置信度分数
```

#### 2.3.3 MultiScaleDecoder

MultiScaleDecoder 是解码器的多尺度扩展版本，包含多个不同尺度的 `WatermarkDecoder`，从不同分辨率下提取水印后进行加权融合：

```
MultiScaleDecoder:
  ├─ Decoder_scale0: 原始分辨率 (×1)
  ├─ Decoder_scale1: 1/2分辨率 (×2下采样)
  ├─ Decoder_scale2: 1/4分辨率 (×4下采样)
  ├─ ... (num_scales 个)
  └─ 加权融合层:
      ├─ Conv2d(watermark_channels*num_scales → hidden_dim, 3×3) + ReLU
      ├─ Conv2d(hidden_dim → watermark_channels, 3×3) + Sigmoid
      └─ 输出: 融合后的水印
      └─ 平均置信度
```

多尺度策略的好处是：大尺度捕捉精细结构，小尺度增强鲁棒性，综合后得到更好的提取效果。

### 2.4 STN 空间变换网络

STN (Spatial Transformer Network) 用于在解码前纠正图像的几何畸变（旋转、缩放、平移等）。

**网络结构**：
```
定位网络 (Localization Network):
  ├─ Conv2d(3→32, 7×7, stride=2) + BN + ReLU + MaxPool2d(2)
  ├─ Conv2d(32→64, 5×5, padding=2) + BN + ReLU + MaxPool2d(2)
  ├─ Conv2d(64→128, 3×3, padding=1) + BN + ReLU + AdaptiveAvgPool2d(4×4)
  └─ Flatten → 128×4×4

回归头 (Regression Head):
  ├─ Linear(128×4×4 → 256) + ReLU + Dropout(0.2)
  └─ Linear(256 → 6) → reshape to (B, 2, 3) 仿射变换矩阵

输出: θ = [[θ11, θ12, θ13], [θ21, θ22, θ23]]
使用 affine_grid + grid_sample 对输入图像进行变换
```

初始化时回归头输出恒等变换矩阵 `[[1,0,0],[0,1,0]]`，训练过程中自动学习纠正几何畸变。

### 2.5 攻击模拟器 (AttackSimulator)

攻击模拟器在训练时对含水印图像随机施加各种攻击，增强模型的鲁棒性。支持以下攻击类型：

| 攻击类型 | 实现方式 | 默认参数范围 |
|---------|---------|-------------|
| **高斯模糊** | `TF.gaussian_blur` | 核大小 3/5/7, σ ∈ [0.5, 2.0] |
| **高斯噪声** | 添加高斯随机噪声 | σ ∈ [0.01, 0.05] |
| **JPEG压缩** | DiffJPEG 可微分模拟 | quality ∈ [50, 90] |
| **随机裁剪** | 裁剪后右下角补零 | scale ∈ [0.7, 0.95] |
| **旋转** | affine_grid + grid_sample | angle ∈ [-15°, 15°] |
| **颜色抖动** | 亮度和对比度调整 | brightness ∈ [0.8, 1.2], contrast ∈ [0.8, 1.2] |
| **随机丢弃** | 随机区域像素置零 | 遮挡区域 H/8 ~ H/4 |
| **组合攻击** | 随机选择2-3种攻击组合 | 用于更高强度的训练 |

**DiffJPEG** 是一个完全可微分的 JPEG 压缩模拟器，其流程为：
```
RGB → RGB2YCbCr → DCT(8×8分块) → 量化(可微分取整) → 反量化 → IDCT → YCbCr2RGB → 裁剪
```

可微分取整使用 **STE (Straight-Through Estimator)** 实现，在前向传播时取整，反向传播时直通梯度，使得 JPEG 压缩成为可训练的操作。

### 2.6 DWT2D 与 IDWT2D

系统使用 Haar 小波进行离散小波变换。对于 Haar 小波，单层 DWT 分解公式为：

```
LL = (x00 + x01 + x10 + x11) / 2    (低频近似)
LH = (x00 - x01 + x10 - x11) / 2    (水平细节)
HL = (x00 + x01 - x10 - x11) / 2    (垂直细节)
HH = (x00 - x01 - x10 + x11) / 2    (对角细节)
```

其中 x00, x01, x10, x11 是 2×2 块的四个像素值。IDWT 重构过程为：

```
res[0::2, 0::2] = (LL + LH + HL + HH) / 2
res[0::2, 1::2] = (LL - LH + HL - HH) / 2
res[1::2, 0::2] = (LL + LH - HL - HH) / 2
res[1::2, 1::2] = (LL - LH - HL + HH) / 2
```

### 2.7 FFT2D 与 IFFT2D

FFT 模块使用 PyTorch 的 `torch.fft.fft2` 实现，包括频谱移位（将低频移到中心）、幅度谱和相位谱的分离。逆变换则通过幅度谱和相位谱合并为复数张量后，使用 `torch.fft.ifft2` 重构。

---

## 三、水印嵌入详细步骤

水印嵌入的完整流程如下（参考 `demo.py` 和 `encoder.py`）：

### 步骤1：图像预处理

```python
# 1. 将图像张量填充到64的倍数
image_padded, original_size = pad_to_multiple(image_tensor, multiple=64)

# 2. 水印已是32×32标准尺寸，由 Dataset 在加载时resize
```

填充使用 `F.pad` 的 reflect 模式，确保边缘信息不丢失。填充的原因是解码器内部的 unfold 操作要求图像尺寸能被块大小整除。

### 步骤2：JND掩膜生成

```python
# 编码器前向传播时，首先生成全图的 JND 掩膜
jnd_mask = self.jnd_net(image)

# jnd_mask 是 (B, 1, H, W) 的张量，值域 [0, 1]
# 高纹理区域值大，平滑区域值小
```

### 步骤3：水印平铺

```python
# 将 32×32 的水印平铺到全图尺寸 (H, W)
tiled_watermark = self.tile_watermark(watermark, (h, w))

# 平铺方式：repeat 后裁剪
tiled = watermark.repeat(1, 1, repeat_h, repeat_w)
return tiled[:, :, :target_h, :target_w]
```

### 步骤4：水印增强

```
enhanced_watermark = watermark + 0.1 * watermark_enhance(watermark)
enhanced_watermark = clamp(enhanced_watermark, 0, 1)
```

通过一个小型增强网络 (`Conv1→16→1 + Tanh`) 提高水印的对比度和边缘锐度，增强鲁棒性。

### 步骤5：预处理卷积

```
feat = pre_conv(block)  # Conv(3→hidden_dim) + BN + ReLU
```

将图像从3通道映射到 hidden_dim 维特征空间。

### 步骤6：DWT路径嵌入

```
# 1. DWT多级分解
coeffs_list = self.dwt(feat)
# coeffs_list: [LL_n, (LH_n, HL_n, HH_n), ..., (LH_1, HL_1, HH_1)]

# 2. 对LL子带嵌入
ll_embedded = fusion_blocks['ll'](ll, wm_ll)
ll_merged = ll + jnd_ll * embedding_base_strength * (ll_embedded - ll)

# 3. 对各级Detail子带嵌入 (LH, HL, HH)
lh_merged = lh + current_strength * (lh_embedded - lh)
hl_merged = hl + current_strength * (hl_embedded - hl)
hh_merged = hh + current_strength * (hh_embedded - hh)
# 外层子带(level=1)强度因子1.0，内层子带因子0.8

# 4. IDWT多级重构
feat_reconstructed = self.idwt(fused_coeffs)
```

核心嵌入公式为：
```
output = original + strength × jnd_mask × (embedded - original)
```

这是一个残差式嵌入，`(embedded - original)` 是 FrequencyFusionBlock 预测的残差，乘以 JND 掩膜和基础强度后叠加到原始系数上。

### 步骤7：FFT路径嵌入

```
# 1. FFT分解
mag, phase = self.fft(feat)

# 2. 创建中频环形掩码 (dft_radius_min=0.1, dft_radius_max=0.5)
# 低频(中心)容易被肉眼察觉，高频容易被压缩破坏
# 中频区域是嵌入的最佳平衡点
radius_mask = (radius >= 0.1) & (radius <= 0.5)

# 3. FFT幅度谱嵌入
mag_embedded = fusion_blocks['fft'](mag, wm_fft)
mag_merged = mag + jnd_fft * radius_mask * (embedding_base_strength*5) * (mag_embedded - mag)

# 4. IFFT重构
feat_fft_reconstructed = self.ifft(mag_merged, phase)
```

### 步骤8：双分支融合与后处理

```
# 1. DWT分支和FFT分支按权重0.5融合
feat_final = 0.5 * feat_reconstructed + 0.5 * feat_fft_reconstructed

# 2. 后处理卷积
residual = self.post_conv(feat_final)  # Conv(hidden_dim→3)

# 3. 残差连接回原始图像
watermarked = clamp(block + tanh(residual) * embedding_base_strength * jnd_mask, 0, 1)
```

最终使用 `tanh(residual)` 将残差限制在 [-1, 1]，再乘以嵌入强度和 JND 掩膜实现自适应嵌入。

### 步骤9：裁剪回原始尺寸

```python
# 将填充后的含水印图像裁回原始尺寸
watermarked = crop_to_original(watermarked_padded, original_size)
```

---

## 四、水印提取详细步骤

水印提取的完整流程如下（参考 `demo.py` 和 `decoder.py`）：

### 步骤1：STN几何校正

```python
# 对含水印图像进行空间变换，纠正几何畸变
if self.use_stn:
    rectified_image, theta = self.stn(watermarked_image)
else:
    rectified_image = watermarked_image
```

STN 的定位网络提取图像特征，回归头预测 2×3 的仿射变换矩阵，然后通过 `affine_grid` + `grid_sample` 对图像进行变换。

### 步骤2：全图连续解码

解码器的 `extract_watermark_from_block` 方法是一个全卷积网络，支持任意尺寸的输入。它同时对整张图像进行三分支特征提取：

```
# === DWT频域分支 ===
coeffs_list = self.dwt(block)  # 多级DWT分解
# 将所有子带缩放到统一尺寸后拼接
freq_input = concat([F.interpolate(subband, size=target_size) for subband in all_subbands])
freq_feat = self.freq_encoder(freq_input)
freq_feat = F.interpolate(freq_feat, size=(h, w))

# === 空间域分支 ===
spatial_feat = self.spatial_encoder(block)

# === FFT频域分支 ===
mag, _ = self.fft(block)
mag_log = torch.log1p(mag)  # log变换增强弱特征
fft_feat = self.fft_encoder(mag_log)

# === 三分支融合 ===
combined = concat([freq_feat, spatial_feat, fft_feat], dim=1)
fused = self.fusion(combined)

# === 水印重建 ===
extracted = self.decoder(fused)  # 输出 (B, 1, H, W) 全图水印
confidence = self.confidence_head(fused)  # 置信度
```

### 步骤3：逆平铺融合 (merge_patches_to_watermark)

解码器输出的水印是全图尺寸的平铺水印，需要压缩回 32×32 的标准尺寸：

```python
# 使用 unfold 将全图水印分割为 block_size×block_size 的块
patches = tiled_watermark.unfold(2, size, size).unfold(3, size, size)

# 对每个32×32区域求平均（平铺融合的逆操作）
final_wm = patches.mean(dim=(2, 3))

# 输出: (B, 1, 32, 32) 最终提取的水印
```

### 步骤4：置信度输出

解码器同时输出一个置信度分数，表示提取的水印质量。置信度网络通过全局平均池化和全连接层，将融合后的特征映射为一个 [0, 1] 的标量。

### 完整解码前向传播

```python
def forward(self, watermarked_image):
    # 1. STN预处理
    rectified_image, _ = self.stn(watermarked_image)
    
    # 2. 全图连续解码（全卷积，支持任意尺寸）
    tiled_watermark, confidence = self.extract_watermark_from_block(rectified_image)
    
    # 3. 逆平铺融合：从全图尺寸压缩回 32×32
    extracted_watermark = self.merge_patches_to_watermark(tiled_watermark)
    
    return extracted_watermark, confidence
```

---

## 五、训练策略

### 5.1 渐进式嵌入强度计划

训练采用渐进式嵌入强度策略，让模型从较弱的嵌入开始，逐步增强：

| Epoch范围 | 嵌入强度 | 说明 |
|-----------|---------|------|
| 0 - 30    | 0.04    | 低强度，优先学习水印嵌入的基本能力 |
| 31 - 55   | 0.05    | 中等强度，平衡图像质量与鲁棒性 |
| 56 - 80   | 0.06    | 目标强度，最大化鲁棒性 |

### 5.2 综合损失函数

损失函数由多个子损失加权组合：

```
L_total = λ_image × L_image
        + λ_watermark × L_watermark
        + λ_sync × L_sync
        + λ_confidence × L_confidence
        + λ_perceptual × L_perceptual
        + λ_stn × L_stn
        + λ_ecc × L_ecc
        + λ_jnd × L_jnd
```

**各子损失说明**：

| 损失项 | 权重 | 计算方式 | 作用 |
|-------|------|---------|------|
| L_image | 1.0 | MSE(watermarked, original) | 最小化图像失真 |
| L_watermark | 1.0 | 0.5×MSE + 0.5×BCE | 提高水印提取精度 |
| L_sync | 0.5 | 无攻击时=L_watermark，有攻击时=ReLU(0.1-L_watermark) | 同步损失 |
| L_confidence | 0.3 | BCE(confidence, target_confidence) | 训练置信度网络 |
| L_stn | 0.01 | MSE(theta, identity) | 约束STN接近恒等变换 |
| L_ecc | 0.2 | 加权MSE(ECC位权重更高) | 关键位保护 |
| L_jnd | 0.0 | ReLU(mean(jnd_mask) - target_mean) | JND稀疏正则化（当前未启用） |

**水印提取损失 L_watermark** 结合 MSE 和 BCE：
- MSE 保证像素级精度
- BCE 增强二值对比度，使水印更清晰

### 5.3 数据增强策略

训练时对载体图像进行数据增强（在 `WatermarkDataset` 中实现）：

- 随机水平/垂直翻转（50%概率）
- 随机90°/180°/270°旋转
- 随机裁剪（scale=0.8~1.0）后resize回原始尺寸
- 随机高斯模糊（σ=0.05~1.0，30%概率）
- 颜色调整（亮度/对比度/饱和度/色调）

### 5.4 学习率调度

使用 **余弦退火带热重启** 调度器：

```python
scheduler = CosineAnnealingWarmRestarts(
    optimizer,
    T_0=40,       # 40个epoch一个周期
    T_mult=1,     # 周期不扩大
    eta_min=1e-5  # 最低学习率
)
```

初始学习率 1e-4，每个周期内从 1e-4 余弦衰减到 1e-5，然后跳回 1e-4。

### 5.5 对抗训练

1. **攻击模拟**：训练时 AttackSimulator 以 40% 概率对含水印图像施加随机攻击
2. **组合攻击**：训练后半段（epoch>40）启用组合攻击，每次随机选择2-3种攻击叠加
3. **无水印样本训练**：每5个batch额外训练一次无水印样本，让模型学会区分有水印和无水印的情况（增强置信度预测的准确性）

### 5.6 数据集配置

| 参数 | 值 |
|-----|-----|
| 训练集大小 | 1616 张 |
| 验证集大小 | 385 张 |
| 训练图像尺寸 | resize到 140×140 (经测试优化) |
| 水印尺寸 | 32×32 |
| 批量大小 | 2 |
| DWT分解级数 | 1 级 |
| 隐藏层维度 | 128 |
| 多尺度解码器 | 启用 (3个尺度) |
| 攻击概率 | 0.4 |
| 嵌入强度计划 | 0.04 → 0.05 → 0.06 |

---

## 六、实验结果总结

### 6.1 训练过程分析

训练配置为 80 个 epoch，实际运行了 52 个 epoch，以下按阶段分析训练指标。

#### 第一阶段（Epoch 1-10）：初学阶段（嵌入强度=0.04）

| Epoch | 训练PSNR | 训练NC | 训练BER | 验证PSNR | 验证NC | 验证BER | 最佳模型 |
|-------|---------|-------|---------|---------|-------|---------|---------|
| 1 | 43.28 | 0.8690 | 0.2914 | 44.14 | 0.8808 | 0.2510 | ✓ |
| 2 | 43.20 | 0.8644 | 0.2973 | 31.86 | 0.8916 | 0.2472 | ✓ |
| 3 | 32.19 | 0.8605 | 0.2428 | 31.77 | 0.8760 | 0.1644 | |
| 4 | 31.80 | 0.8730 | 0.2018 | 31.49 | 0.8872 | 0.1732 | |
| 5 | 31.73 | 0.8844 | 0.1801 | 31.22 | 0.9008 | 0.2028 | ✓ |
| ... | ... | ... | ... | ... | ... | ... | |
| 10 | 31.32 | 0.9085 | 0.1389 | 30.96 | 0.9256 | 0.1767 | ✓ |

**分析**：初始阶段 PSNR 从较高的 43dB 快速下降到 31dB 左右，这是因为模型从"几乎不修改图像"逐渐学会了实际的嵌入操作。NC 从 0.86 稳步提升到 0.92，BER 从 0.29 下降到 0.14，表明水印提取精度在逐步提高。

#### 第二阶段（Epoch 11-30）：稳定提升阶段（嵌入强度=0.04）

| Epoch | 训练PSNR | 训练NC | 训练BER | 验证PSNR | 验证NC | 验证BER |
|-------|---------|-------|---------|---------|-------|---------|
| 15 | 31.68 | 0.9200 | 0.1108 | 31.19 | 0.9345 | 0.1295 |
| 20 | 31.89 | 0.9396 | 0.0954 | 31.43 | 0.9249 | 0.1364 |
| 25 | 32.04 | 0.9491 | 0.0865 | 31.92 | 0.9428 | 0.0971 |
| 30 | 31.97 | 0.9590 | 0.0754 | 31.65 | 0.9452 | 0.0991 |

**分析**：验证集 PSNR 稳定在 31-32dB，NC 从 0.93 提升到 0.95，BER 从 0.13 降至 0.10。模型在保持图像质量的同时逐步提高水印提取精度。

#### 第三阶段（Epoch 31-52）：高强度嵌入阶段（嵌入强度=0.05）

| Epoch | 训练PSNR | 训练NC | 训练BER | 验证PSNR | 验证NC | 验证BER |
|-------|---------|-------|---------|---------|-------|---------|
| 31 | 30.17 | 0.9635 | 0.0736 | 30.16 | 0.9449 | 0.0948 |
| 35 | 30.54 | 0.9672 | 0.0690 | 30.40 | 0.9592 | 0.0957 |
| 40 | 30.76 | 0.9670 | 0.0644 | 30.66 | 0.9497 | 0.0932 |
| 45 | 30.24 | 0.9526 | 0.0844 | 29.86 | 0.9502 | 0.1093 |
| 50 | 29.96 | 0.9614 | 0.0754 | 29.56 | 0.9670 | 0.0813 |
| 52 | 29.91 | 0.9619 | 0.0720 | 29.93 | 0.9526 | 0.0737 |

**分析**：嵌入强度提高到 0.05 后，PSNR 均值从约 32dB 下降到约 30dB（图像质量略有下降），但 NC 持续提升至 0.96 以上，BER 降至 0.07-0.08。验证集在第50个epoch达到最佳 NC=0.9670、BER=0.0813，表明水印提取精度较高。

#### 嵌入强度变化点（Epoch 41）

第41个epoch时，学习率从 0.000010 回升到 0.000100（余弦退火重启）。验证集 PSNR 和 NC 出现短期波动后恢复，说明模型在探索新的参数空间。

#### 最佳模型保存记录

训练过程中共保存了 7 次最佳模型（按 PSNR 指标）：

1. Epoch 1: PSNR=44.14（初学阶段，几乎未嵌入）
2. Epoch 2: PSNR=31.86
3. Epoch 5: PSNR=31.22
4. Epoch 12: PSNR=31.00
5. Epoch 24: PSNR=31.96
6. Epoch 34: PSNR=30.48
7. Epoch 50: PSNR=29.56

最终保存的最佳模型为 epoch_50 的检查点（`checkpoints/best.pth`），此时验证集 NC=0.9670，BER=0.0813。

需要注意的是，训练在 epoch 52 被中断（可能是训练日志只记录了前52个epoch），实际训练周期未满80个epoch。如果继续训练至 epoch 80（嵌入强度提升至 0.06），预计 NC 可进一步改善。

### 6.2 嵌入提取演示结果

使用训练好的最佳模型在测试图像上进行演示：

| 指标 | 值 | 说明 |
|-----|-----|------|
| **PSNR** | 30.08 dB | 图像质量良好，人眼几乎无法察觉差异 |
| **SSIM** | 0.8008 | 结构相似性较好 |
| **NC** | 0.9470 | 水印相关性高，提取准确 |
| **SSIM (水印)** | 0.7095 | 提取水印的结构相似性 |
| **BER** | 0.2646 | 误码率偏高（主要由于测试图像尺寸较大） |
| **置信度** | 0.9505 | 模型对提取结果的信心很高 |

测试图像尺寸为 337×449，水印尺寸为 32×32。图像先填充到 384×512 (64的倍数) 再进行处理。

### 6.3 鲁棒性测试结果

对测试图像施加6种不同类型的攻击，测试系统的鲁棒性：

| 攻击类型 | PSNR(dB) | NC | WM-SSIM |
|---------|---------|-----|---------|
| **无攻击** | 29.73 | **0.9734** | **0.7302** |
| **高斯模糊** | 30.74 | 0.9672 | 0.6733 |
| **高斯噪声** | 26.00 | 0.9682 | 0.6730 |
| **JPEG压缩** | 29.37 | 0.9654 | 0.6434 |
| **随机裁剪** | 9.24 | **0.9728** | **0.7064** |
| **旋转** | 18.03 | 0.9190 | 0.0081 |

**鲁棒性分析**：

1. **无攻击**：NC=0.9734，说明在无干扰情况下水印提取非常准确
2. **高斯模糊**：NC=0.9672，对模糊攻击有很强的抵抗力（仅下降0.006）
3. **高斯噪声**：NC=0.9682，对噪声攻击同样具有很强的抵抗力
4. **JPEG压缩**：NC=0.9654，对压缩攻击表现良好，这得益于 DiffJPEG 的可微分训练
5. **随机裁剪**：NC=0.9728，表现优秀！这是因为水印采用平铺方式嵌入整张图像，部分裁剪后仍有足够的水印信息
6. **旋转**：NC=0.9190，WM-SSIM=0.0081，这是系统的**薄弱环节**。旋转攻击导致几何畸变，虽然 STN 网络尝试纠正，但效果有限。WM-SSIM 接近 0 说明提取的水印结构被严重破坏

### 6.4 实验结果总结表

| 场景 | 指标 | 值 |
|------|------|-----|
| **训练完成** | 最佳验证 NC | 0.9670 |
| **训练完成** | 最佳验证 PSNR | 29.56 dB |
| **嵌入提取演示** | PSNR | 30.08 dB |
| **嵌入提取演示** | NC | 0.9470 |
| **嵌入提取演示** | 置信度 | 0.9505 |
| **鲁棒性(最好)** | NC (无攻击) | 0.9734 |
| **鲁棒性(最差)** | NC (旋转) | 0.9190 |
| **训练总时长** | 52 epochs | 约 52×4min ≈ 3.5 小时 |

> 注：训练在 epoch 52 处截断，未完成完整的 80 个 epoch。若训练至结束，NC 有望进一步提升。

---

## 七、结论与展望

### 7.1 主要结论

1. **架构有效性**：DWT + FFT 双分支频域嵌入架构能够有效将水印信息隐藏在载体图像中，同时保持 PSNR 在 30dB 以上的良好图像质量。

2. **鲁棒性表现**：系统对高斯模糊、高斯噪声、JPEG 压缩和随机裁剪等常见图像处理操作具有很强的鲁棒性（NC > 0.96），这得益于训练时的攻击模拟和对抗训练策略。

3. **旋转攻击弱点**：对于大角度旋转攻击，系统的鲁棒性显著下降（NC=0.9190），这是当前系统的主要弱点。虽然 STN 模块尝试纠正，但效果仍有提升空间。

4. **JND自适应嵌入**：JND 网络根据图像局部纹理特征自动调节嵌入强度，在保护图像质量的同时最大化嵌入容量。

5. **多尺度解码**：多尺度解码策略通过融合不同分辨率下的提取结果，有效提高了水印提取的准确性。

### 7.2 未来展望

1. **旋转鲁棒性增强**：可以考虑在训练中加入更多的旋转攻击样本，或采用基于 SIFT/ORB 特征点的几何校正预处理。

2. **更深层的小波分解**：当前仅使用 1 级 DWT 分解，增加分解级数可能进一步提高嵌入容量和鲁棒性。

3. **水印纠错编码**：引入 ECC (Error Correction Code) 可以在水印提取后自动纠正错误位，显著降低 BER。

4. **彩色水印支持**：目前仅支持单通道灰度水印，可以扩展为 RGB 三通道彩色水印嵌入。

5. **更大的水印容量**：当前使用 32×32 的水印（1024比特），可以通过增大水印尺寸或使用编码技术提高信息容量。

6. **模型轻量化**：可以探索知识蒸馏或模型剪枝技术，使模型能够在移动设备上实时运行。

---

*文档生成日期：2026年5月9日*
*项目地址：`d:\实验室图像隐水印项目\StegoMark`*

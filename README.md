# StegoMark - 基于 DWT + 深度学习的盲水印系统

StegoMark 是一个基于离散小波变换 (DWT) 和深度学习的图像盲水印系统，采用 **Encoder-Attack-Decoder** 架构，结合 DWT 与 FFT 双频域嵌入路径，并集成 JND 自适应嵌入、STN 几何校正、多尺度解码、可微分 JPEG 模拟等关键技术，实现了高鲁棒性、高隐蔽性的水印嵌入与提取功能。

## 目录

- [系统架构](#系统架构)
- [核心技术概览](#核心技术概览)
- [核心算法与技术原理](#核心算法与技术原理)
- [编码器架构](#编码器架构)
- [解码器架构](#解码器架构)
- [攻击模拟器](#攻击模拟器)
- [频域变换模块](#频域变换模块)
- [损失函数](#损失函数)
- [超参数配置](#超参数配置)
- [训练策略](#训练策略)
- [数据处理](#数据处理)
- [评估指标](#评估指标)
- [水印工具](#水印工具)
- [性能指标](#性能指标)
- [项目结构](#项目结构)
- [安装依赖](#安装依赖)
- [快速开始](#快速开始)
- [注意事项](#注意事项)

---

## 系统架构

StegoMark 采用经典的 **Encoder-Attack-Decoder** 三阶段架构，由 `WatermarkNet` 统一封装：

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐     ┌──────────────┐
│   Encoder   │ ──► │ AttackSimulator  │ ──► │     STN     │ ──► │   Decoder    │
│  (水印嵌入)  │     │   (攻击模拟)      │     │ (几何校正)   │     │  (水印提取)   │
└─────────────┘     └──────────────────┘     └─────────────┘     └──────────────┘
      ▲                                                                │
      │                                                                ▼
  载体图像 + 水印                                              提取水印 + 置信度
```

**前向传播流程**：

1. **编码**：`watermarked = encoder(image, watermark)` — 将水印嵌入载体图像
2. **攻击模拟**：`attacked = attack_simulator(watermarked)` — 模拟各种图像攻击
3. **几何校正**：`rectified, theta = stn(attacked)` — STN 自动纠正几何畸变
4. **解码**：`extracted_wm, confidence = decoder(rectified)` — 提取水印并预测置信度

**WatermarkNet 组成**：

| 子模块 | 类名 | 核心参数 |
|--------|------|----------|
| 编码器 | `WatermarkEncoder` | hidden_dim=128, levels=1, wavelet='haar' |
| 攻击模拟器 | `AttackSimulator` | prob=0.5 |
| 空间变换网络 | `SpatialTransformer` | in_channels=3, hidden_dim=128 |
| 解码器 | `MultiScaleDecoder` | num_scales=3 |

---

## 核心技术概览

本项目融合了以下关键技术和算法：

| 技术 | 全称 | 作用 |
|------|------|------|
| **DWT** | 离散小波变换 (Discrete Wavelet Transform) | 多级频域分解，将水印嵌入小波子带 |
| **FFT** | 快速傅里叶变换 (Fast Fourier Transform) | 全局频域嵌入，增强平移鲁棒性 |
| **JND** | 恰可察觉差异 (Just Noticeable Difference) | 感知自适应嵌入强度控制 |
| **STN** | 空间变换网络 (Spatial Transformer Network) | 自动纠正几何攻击造成的畸变 |
| **Channel Attention** | 通道注意力机制 | 选择性增强水印特征融合 |
| **Residual Learning** | 残差学习 | 控制嵌入强度，保证图像质量 |
| **DiffJPEG** | 可微分 JPEG 模拟 | 使网络学习抗 JPEG 压缩能力 |
| **Multi-Scale Decoding** | 多尺度解码 | 增强抗缩放攻击能力 |
| **ECC** | 纠错编码 (Error Correction Code) | Hamming + RS 编码增强水印可靠性 |
| **Arnold Scrambling** | Arnold 猫映射置乱 | 增强水印安全性 |
| **Contrastive Learning** | 对比学习 | 区分有/无水印图像，提升置信度 |

---

## 核心算法与技术原理

### 3.1 离散小波变换 (DWT) 算法原理

#### 数学基础

小波变换基于**多分辨率分析理论** (MRA)，通过尺度函数 φ(x) 和小波函数 ψ(x) 对信号进行多尺度分解：

```
f(x) = Σ c_{J,k} · φ_{J,k}(x) + Σ_{j=1}^{J} Σ_k d_{j,k} · ψ_{j,k}(x)
```

其中 c_{J,k} 为近似系数（低频），d_{j,k} 为细节系数（高频）。

#### Haar 小波

Haar 小波是最简单的小波基，其尺度函数和小波函数定义为：

```
φ(x) = 1,  x ∈ [0, 1)
      = 0,  otherwise

ψ(x) =  1,  x ∈ [0, 0.5)
      = -1,  x ∈ [0.5, 1)
      =  0,  otherwise
```

#### 二维 DWT 分解

二维 DWT 通过行分解和列分解的级联实现，将图像分解为 4 个子带：

```
                    ┌─────────┬─────────┐
                    │   LL    │   HL    │
 输入图像 ──DWT──►  ├─────────┼─────────┤
                    │   LH    │   HH    │
                    └─────────┴─────────┘
```

- **LL (低频-低频)**：近似子带，包含图像主要能量和低频信息
- **LH (低频-高频)**：水平细节子带，捕获水平边缘
- **HL (高频-低频)**：垂直细节子带，捕获垂直边缘
- **HH (高频-高频)**：对角细节子带，捕获对角纹理

Haar 小波的精确计算公式（本项目实现）：

```
LL = (x[0::2,0::2] + x[0::2,1::2] + x[1::2,0::2] + x[1::2,1::2]) / 2
LH = (x[0::2,0::2] - x[0::2,1::2] + x[1::2,0::2] - x[1::2,1::2]) / 2
HL = (x[0::2,0::2] + x[0::2,1::2] - x[1::2,0::2] - x[1::2,1::2]) / 2
HH = (x[0::2,0::2] - x[0::2,1::2] - x[1::2,0::2] + x[1::2,1::2]) / 2
```

#### 多级分解

多级分解对 LL 子带递归应用 DWT，形成金字塔结构：

```
Level 2:  [LL₂ | HL₂]     Level 1:  [LL₂ | HL₂ | HL₁]
          [LH₂ | HH₂]               [LH₂ | HH₂ | LH₁]
                                              [   HH₁   ]
```

本项目使用 **2 级 Haar 分解**，共产生 7 个子带（1 个 LL₂ + 6 个细节子带）。

#### 选择 DWT 用于水印嵌入的理由

1. **频域分离**：将图像能量分布到不同频带，便于在特定频带嵌入水印
2. **能量集中**：大部分能量集中在 LL 子带，细节子带能量低但人眼不敏感
3. **人眼感知特性**：人眼对高频细节不敏感，在 LH/HL/HH 子带嵌入水印难以察觉
4. **多分辨率特性**：不同层级的子带提供不同粒度的嵌入空间

#### Haar 小波的选择理由

- **计算高效**：仅需加减法和移位操作，无需滤波器卷积
- **精确重构**：Haar 变换可精确实现（无滤波器截断误差），保证 IDWT 完美恢复
- **轻量级**：滤波器长度仅为 2，适合深度学习中的可微分实现
- **正交性**：Haar 小波是正交小波，分解后各子带无冗余信息

---

### 3.2 快速傅里叶变换 (FFT) 嵌入算法

#### 数学基础

二维离散傅里叶变换 (2D-DFT) 将图像从空间域转换到频率域：

```
F(u,v) = Σ_x Σ_y f(x,y) · exp(-j2π(ux/M + vy/N))
```

其中 F(u,v) 为复数频谱，可分解为幅度谱和相位谱：

```
F(u,v) = |F(u,v)| · exp(j·∠F(u,v))
       = 幅度谱   ×   相位谱
```

#### 幅度谱与相位谱的物理意义

- **幅度谱 |F(u,v)|**：反映图像中各频率分量的强度，低频分量对应图像整体亮度，高频分量对应细节和边缘
- **相位谱 ∠F(u,v)**：反映图像中各频率分量的位置信息，决定了图像的结构和形状

#### 中频嵌入策略

本项目选择在 FFT 幅度谱的**中频区域**（归一化半径 0.1 ~ 0.5）嵌入水印，理由如下：

| 频率区域 | 半径范围 | 特点 | 嵌入效果 |
|----------|----------|------|----------|
| 低频 | 0 ~ 0.1 | 图像主要能量，修改影响画质 | 隐蔽性差 |
| **中频** | **0.1 ~ 0.5** | **能量适中，人眼不敏感** | **兼顾鲁棒性与隐蔽性** |
| 高频 | 0.5 ~ 1.0 | 细节信息，易被压缩/滤波去除 | 鲁棒性差 |

中频区域既不会显著影响图像视觉质量，又不会被常见的图像处理操作（如 JPEG 压缩、低通滤波）轻易破坏。

#### 幅度谱修改 vs 相位谱修改

本项目选择修改**幅度谱**而非相位谱，原因如下：

- **幅度谱修改**：对图像整体亮度有轻微影响，但不会破坏图像结构，且修改幅度可控
- **相位谱修改**：对图像结构影响极大，微小修改即可导致图像严重失真

#### FFT 嵌入对平移攻击的天然鲁棒性

傅里叶变换的平移性质保证了 FFT 嵌入水印的平移不变性：

```
若 f(x,y) 的 DFT 为 F(u,v)，则 f(x-x₀, y-y₀) 的 DFT 为：
F(u,v) · exp(-j2π(ux₀/M + vy₀/N))
```

即空间域的平移仅导致频域的相位变化，**幅度谱保持不变**。因此基于幅度谱嵌入的水印天然具有抗平移攻击的能力。

---

### 3.3 双频域融合策略 (DWT + FFT)

#### DWT 与 FFT 的互补性

| 特性 | DWT | FFT |
|------|-----|-----|
| **空间局部性** | 强（小波基具有紧支撑） | 弱（傅里叶基全局支撑） |
| **频率局部性** | 多分辨率（不同尺度不同频带） | 全局频率（单一分辨率） |
| **捕获能力** | 局部空间-频率特征 | 全局频率特征 |
| **平移不变性** | 无 | 幅度谱具有平移不变性 |
| **计算复杂度** | O(N) | O(N log N) |

DWT 擅长捕获**局部空间-频率特征**，适合在图像的特定区域和频带嵌入水印；FFT 擅长捕获**全局频率特征**，适合嵌入对全局变换鲁棒的水印信息。两者融合可同时获得局部和全局的鲁棒性。

#### 融合权重设计

```
feat_final = 0.5 × feat_dwt_reconstructed + 0.5 × feat_fft_reconstructed
```

双分支等权重融合（0.5/0.5）的理由：

1. **均衡贡献**：DWT 和 FFT 路径分别处理不同频域特征，等权重确保两路信息同等重要
2. **互补增益**：DWT 路径提供空间局部性，FFT 路径提供平移不变性，等权重融合最大化互补效果
3. **简化调参**：避免引入额外的融合权重超参数，减少过拟合风险

---

### 3.4 JND (Just Noticeable Difference) 感知模型

#### 视觉感知理论基础

JND 源自**人眼对比度敏感度函数** (Contrast Sensitivity Function, CSF) 的研究。CSF 描述了人眼对不同空间频率的对比度敏感度：

- 人眼对**中频**（约 4-8 cycles/degree）最敏感
- 对**低频**和**高频**的敏感度下降
- 在**纹理复杂区域**，人眼对变化的敏感度降低（掩蔽效应）
- 在**平滑区域**，人眼对变化非常敏感

#### 自适应嵌入原理

JND 掩膜的核心思想：**在每个像素位置计算人眼可感知的最小变化阈值，将水印嵌入强度控制在该阈值以内**。

```
嵌入强度 = base_strength × JND_mask(x,y)

其中：
  - 纹理区域：JND_mask 值高 → 允许更强嵌入 → 鲁棒性提升
  - 平滑区域：JND_mask 值低 → 限制嵌入强度 → 隐蔽性保证
```

#### CNN 生成 JND 掩膜

本项目使用轻量级 CNN 自动学习 JND 掩膜，而非传统的手工计算方法：

```
输入图像 (B,3,H,W)
  → Conv2d(3, 16, 3, pad=1) → ReLU          # 浅层特征提取
  → Conv2d(16, 16, 3, pad=2, dilation=2) → ReLU  # 膨胀卷积扩大感受野
  → Conv2d(16, 1, 1) → Sigmoid               # 生成 [0,1] 掩膜
  → JND 掩膜 (B,1,H,W)
```

**膨胀卷积 (Dilation=2)** 的设计思路：在不增加参数量和计算量的前提下，将感受野从 3×3 扩大到 5×5，使 JND 掩膜能够感知更大范围的纹理信息，更准确地估计局部感知阈值。

**参数量**：约 2,785 个参数，极其轻量，不影响整体推理速度。

#### JND 控制嵌入强度的数学表达

在编码器最终输出中，JND 掩膜控制残差嵌入强度：

```
watermarked = clamp(block + tanh(residual) × 0.1 × jnd_mask, 0, 1)
```

- `tanh(residual)`：将残差限制在 [-1, 1]，保证修改量有界
- `× 0.1`：基础嵌入强度，控制全局最大修改量不超过 ±0.1
- `× jnd_mask`：像素级自适应调节，纹理区域允许更大修改

在 DWT 融合中，JND 掩膜同样控制各子带的嵌入强度：

```
LL 子带：ll_merged = ll + jnd_ll × 0.1 × (ll_embedded - ll)    # 低强度保护画质
Detail 子带：lh_merged = lh + jnd_subband × level_factor × (lh_embedded - lh)
  外层 level_factor = 1.0
  内层 level_factor = 0.8
```

---

### 3.5 空间变换网络 (STN) 几何校正算法

#### STN 原理

空间变换网络 (Spatial Transformer Network) 是一种可微分的空间变换模块，能够在不修改网络架构的情况下，自动学习对输入图像进行空间变换。

STN 由三个核心组件构成：

1. **定位网络 (Localization Network)**：从输入图像预测变换参数
2. **网格生成器 (Grid Generator)**：根据变换参数生成采样网格
3. **采样器 (Sampler)**：根据采样网格对输入图像进行双线性采样

#### 仿射变换参数化

本项目使用 **2×3 仿射变换矩阵** θ 参数化空间变换：

```
⎡ x' ⎤   ⎡ θ₁₁  θ₁₂  θ₁₃ ⎤ ⎡ x ⎤
⎢    ⎥ = ⎢                  ⎥ ⎢   ⎥
⎣ y' ⎦   ⎣ θ₂₁  θ₂₂  θ₂₃ ⎦ ⎣ y ⎦
          ⎣    1  ⎦
```

该矩阵可表示旋转、缩放、平移及其组合：

- **旋转**：θ₁₁=cos(α), θ₁₂=-sin(α), θ₂₁=sin(α), θ₂₂=cos(α)
- **缩放**：θ₁₁=s, θ₂₂=s
- **平移**：θ₁₃=tₓ, θ₂₃=tᵧ

#### 网格生成与双线性采样

```
1. 生成规则网格 G = {(xᵢ, yᵢ)} 覆盖输出图像
2. 变换网格：G' = θ · G  (仿射变换)
3. 双线性采样：output(xᵢ,yᵢ) = Σ_n Σ_m input(n,m) · max(0, 1-|x'ᵢ-n|) · max(0, 1-|y'ᵢ-m|)
```

双线性采样是可微分的，使得梯度可以通过采样器反向传播到定位网络。

#### 恒等变换初始化策略

定位网络最后一层（回归头）的初始化：

```
权重初始化为零矩阵
偏置初始化为 [1, 0, 0, 0, 1, 0]  → 对应恒等变换矩阵
```

**意义**：训练初期 STN 不对输入做任何变换（恒等变换），避免随机初始化导致的图像扭曲，保证训练稳定性。随着训练进行，STN 逐渐学习到纠正几何攻击所需的变换参数。

---

### 3.6 通道注意力机制 (Channel Attention)

#### SE-Net 风格通道注意力

本项目采用 SE-Net (Squeeze-and-Excitation Network) 风格的通道注意力机制，核心操作分为两步：

1. **Squeeze（压缩）**：通过全局平均池化将每个通道压缩为单个标量
2. **Excitation（激励）**：通过全连接层学习通道间的重要性权重

```
输入 (B, C, H, W)
  → 全局平均池化 → (B, C, 1, 1)
  → FC(C, C/r) → ReLU → FC(C/r, C) → Sigmoid  (r 为压缩比)
  → 通道权重 (B, C, 1, 1)
  → 输入 × 权重 → 加权输出 (B, C, H, W)
```

#### 编码器中的注意力（FrequencyFusionBlock）

```
注意力路径：
  [dwt_coeff; wm_feat] (B, 2C, H, W)
  → Conv2d(2C, C//4, 1) → ReLU     # 降维到 C/4（压缩比 4:1）
  → Conv2d(C//4, C, 1) → Sigmoid    # 升维回 C
  → 注意力权重 (B, C, H, W)

融合输出：dwt_coeff + attn × fused
```

注意力权重控制融合特征 `fused` 中各通道的贡献，使网络能够选择性增强与水印相关的频域特征。

#### 解码器中的注意力（AttentionBlock）

```
输入 (B, C, H, W)
  → Conv2d(C, C//8, 1) → ReLU      # 降维到 C/8（压缩比 8:1）
  → Conv2d(C//8, C, 1) → Sigmoid   # 升维回 C
  → 注意力权重 (B, C, H, W)

输出：输入 × 注意力权重
```

解码器使用更大的压缩比（8:1），在减少计算量的同时保持注意力效果。

---

### 3.7 残差学习策略

#### 数学原理

残差学习源自 ResNet，核心思想是学习残差映射 F(x) = H(x) - x，而非直接学习目标映射 H(x)：

```
H(x) = x + F(x)
```

其中 x 为恒等映射（跳跃连接），F(x) 为残差函数。

#### 编码器中的残差嵌入

本项目将残差学习应用于水印嵌入，最终的嵌入公式为：

```
watermarked = clamp(block + tanh(residual) × 0.1 × jnd_mask, 0, 1)
```

各部分含义：

| 组件 | 作用 |
|------|------|
| `block` | 原始图像（恒等映射） |
| `tanh(residual)` | 残差信号，tanh 限制在 [-1, 1] |
| `× 0.1` | 基础嵌入强度，全局最大修改量 ±0.1 |
| `× jnd_mask` | 像素级自适应强度调节 |

#### 残差强度 0.1 的设计考量

- **PSNR 保证**：修改量 ±0.1 对应的理论 PSNR 下界约为 20×log₁₀(1/0.1) = 20 dB，实际由于 JND 掩膜的局部调节，PSNR 可达 37+ dB
- **视觉不可察觉**：0.1 的修改量在 [0,1] 归一化空间中仅占 10%，人眼几乎无法察觉
- **训练稳定性**：较小的残差范围使梯度更稳定，避免训练初期的大幅震荡

#### 残差块 (ResidualBlock) 中的跳跃连接

```
输入 x → Conv2d(C, C, 3, pad=1) → BN → ReLU → Conv2d(C, C, 3, pad=1) → BN → (+x) → ReLU → 输出
```

跳跃连接使梯度可以直接回传，缓解深层网络的梯度消失问题，同时保留原始特征信息。

---

### 3.8 可微分 JPEG 压缩模拟

#### JPEG 压缩标准流程

标准 JPEG 压缩包含以下步骤：

```
RGB → 色彩空间转换(YCbCr) → 8×8 分块 → DCT 变换 → 量化 → 熵编码
                                                                    ↓
RGB ← 色彩空间逆转换 ← 8×8 合块 ← IDCT 变换 ← 反量化 ← 熵解码
```

#### 可微分化的关键挑战

JPEG 压缩中的**量化步骤**使用 `round()` 函数将 DCT 系数映射到整数，而 `round()` 的梯度几乎处处为零，无法通过反向传播训练。

#### 直通估计器 (STE) 原理

本项目采用**直通估计器 (Straight-Through Estimator, STE)** 解决量化不可导的问题：

```
前向传播：y = round(x)         # 正常量化
反向传播：∂L/∂x = ∂L/∂y       # 梯度直通，忽略 round 的梯度
```

STE 假设量化操作的梯度为 1，使得梯度可以"直通"量化层，从而端到端训练整个网络。

#### DCT 变换的矩阵实现

8×8 DCT 变换通过矩阵乘法实现，天然可导：

```
DCT:  Y = T × X × Tᵀ     (T 为 8×8 DCT 基矩阵)
IDCT: X = Tᵀ × Y × T
```

其中 DCT 基矩阵 T 的元素为：

```
T[k,n] = α(k) × cos(π(2n+1)k / 16)

α(0) = √(1/8),  α(k) = √(2/8) for k > 0
```

#### 量化表标准化

使用 **ITU-R BT.601** 标准量化表：

- **Y 通道（亮度）量化表**：标准 JPEG 亮度量化表，低频量化步长小，高频量化步长大
- **CbCr 通道（色度）量化表**：标准 JPEG 色度量化表，整体量化步长大于亮度

#### 质量因子 Q 到量化步长的映射

```
if Q < 50:
    scale = 5000 / Q
else:
    scale = 200 - 2 × Q

quantization_step = max(1, floor((base_table × scale + 50) / 100))
```

Q 值越低，量化步长越大，压缩率越高，图像质量损失越大。本项目训练时 Q 范围为 [50, 90]。

#### 可微分 JPEG 如何提升抗压缩能力

在训练过程中，可微分 JPEG 模拟器作为攻击模拟器的一部分，使编码器学习到**抗量化的嵌入策略**：

1. 编码器嵌入水印后，经过 DiffJPEG 模拟压缩
2. 解码器从压缩后的图像中提取水印
3. 水印提取损失反向传播通过 STE 传回编码器
4. 编码器逐渐学习将水印信息嵌入到**量化后不易丢失**的 DCT 系数位置

---

### 3.9 多尺度解码策略

#### 理论基础

多尺度解码借鉴了**特征金字塔网络 (FPN)** 的思想：不同尺度的特征包含不同层次的信息，融合多尺度特征可以增强对尺度变化的鲁棒性。

#### 三尺度解码器设计

```
输入图像 ──► Scale 0 (原始尺寸) ──► Decoder₀ ──► wm₀ (B,3,64,64)
         │
         ├──► 下采样 2× ──────────► Decoder₁ ──► wm₁ (B,3,64,64)
         │
         └──► 下采样 4× ──────────► Decoder₂ ──► wm₂ (B,3,64,64)

[wm₀; wm₁; wm₂] (B,9,64,64)
  → Conv2d(9, 64, 3, pad=1) → ReLU → Conv2d(64, 3, 3, pad=1) → Sigmoid → 融合水印
```

| 尺度 | 下采样倍数 | 作用 |
|------|-----------|------|
| Scale 0 | 1× | 捕获原始分辨率的水印特征 |
| Scale 1 | 2× | 捕获 2 倍下采样后的水印特征，抗 2× 缩放攻击 |
| Scale 2 | 4× | 捕获 4 倍下采样后的水印特征，抗 4× 缩放攻击 |

#### 逆平铺融合算法 (merge_patches_to_64x64)

对于任意尺寸的输入图像，解码器输出全图尺寸的平铺水印，需要通过逆平铺融合还原为 64×64 水印：

```
1. 将全图水印用 unfold 切分为多个 64×64 的 Patch
2. 对所有 Patch 取平均：wm_final = mean(patches)
3. 平均操作消除边界不一致，提升提取稳定性
```

---

### 3.10 ECC 纠错编码技术

#### 信道编码与水印的关系

数字水印可视为一种**通信信道**：编码器是发送端，攻击是信道噪声，解码器是接收端。信道编码通过添加冗余信息，使接收端能够检测和纠正传输错误。

#### Hamming(7,4) 编码

**基本参数**：
- 数据位 k = 4，码字位 n = 7，校验位 r = 3
- 最小汉明距离 d_min = 3
- 纠错能力：可纠正 1 位错误，检测 2 位错误

**生成矩阵**：

```
G = ⎡1 0 0 0 1 1 0⎤
    ⎢0 1 0 0 1 0 1⎥
    ⎢0 0 1 0 0 1 1⎥
    ⎣0 0 0 1 1 1 1⎦
```

**校验矩阵**：

```
H = ⎡1 1 1 0 1 0 0⎤
    ⎢1 0 1 1 0 1 0⎥
    ⎣0 1 1 1 0 0 1⎦
```

**编解码流程**：
- 编码：c = d × G（4 位数据 → 7 位码字）
- 解码：s = r × Hᵀ（计算校验子），根据校验子定位错误位并纠正

#### Reed-Solomon RS(255,223) 编码

**基本参数**：
- 数据符号 k = 223，码字符号 n = 255，校验符号 2t = 32
- 纠错能力 t = 16 个符号
- 基于 GF(2⁸) 有限域运算
- 原多项式：x⁸ + x⁴ + x³ + x² + 1 (0x11D)

**纠错能力**：RS(255,223) 可纠正最多 16 个符号错误，即最多 16 字节的突发错误。这远超 Hamming 编码的 1 位纠错能力，适合应对水印提取中的连续错误。

#### ECC 引导损失设计

训练时使用 ECC 引导损失，对关键区域（ECC 校验位）赋予更高权重：

```
weights = 1.0 + mask × 4.0    # ECC 位权重 5.0，普通位权重 1.0
L_ecc = mean(weights × (pred - target)²)
```

关键区域（图像顶部 1/4）被标记为 ECC 关键区域，训练时这些区域的提取精度被重点优化。

---

### 3.11 Arnold 置乱算法

#### Arnold 猫映射数学定义

Arnold 猫映射 (Arnold Cat Map) 是一种二维混沌映射，定义在 N×N 的正方形图像上：

**正变换**：

```
⎡x'⎤   ⎡1 1⎤ ⎡x⎤       ⎡(x + y) mod N    ⎤
⎢  ⎥ = ⎢   ⎥ ⎢ ⎥   =   ⎢                  ⎥
⎣y'⎦   ⎣1 2⎦ ⎣y⎦       ⎣(x + 2y) mod N   ⎦
```

**逆变换**：

```
⎡x⎤   ⎡ 2 -1⎤ ⎡x'⎤      ⎡(2x' - y') mod N   ⎤
⎢ ⎥ = ⎢     ⎥ ⎢  ⎥  =  ⎢                    ⎥
⎣y⎦   ⎣-1  1⎦ ⎣y'⎦      ⎣(-x' + y') mod N   ⎦
```

#### 置乱周期性

Arnold 映射具有周期性，即经过若干次迭代后图像恢复原始状态。周期 T 与图像尺寸 N 有关：

- N = 64 时，周期 T = 48
- N = 128 时，周期 T = 96
- N = 256 时，周期 T = 192

**密钥空间**：置乱次数 k（1 ≤ k < T）可作为密钥，提供 T-1 种不同的置乱状态。

#### 安全性增强

Arnold 置乱对水印安全性的增强体现在：

1. **扰乱水印结构**：置乱后水印的像素位置被打乱，攻击者无法直接识别水印内容
2. **分散错误**：攻击造成的局部错误被分散到整个水印图像中，降低连续错误的影响
3. **密钥保护**：需要正确的置乱次数才能恢复水印，增加破解难度

---

### 3.12 对比学习与置信度预测

#### 对比损失 (Contrastive Loss)

对比损失用于区分有水印和无水印图像：

```
L_contrastive = max(0, margin - ||f_pos - f_neg||)

其中：
  f_pos：有水印图像的特征
  f_neg：无水印图像的特征
  margin = 1.0
```

目标：使有水印和无水印图像在特征空间中的距离至少为 margin。

#### 置信度预测头

解码器内置置信度预测头，输出水印存在的概率：

```
fused_features → AdaptiveAvgPool2d(1) → Flatten
  → Linear(64, 128) → ReLU → Dropout(0.3)
  → Linear(128, 1) → Sigmoid → confidence ∈ [0, 1]
```

#### 无水印样本训练策略

训练过程中每 5 个 batch 插入无水印样本：

1. 随机选择水印编码到图像中
2. 解码器提取水印并预测置信度
3. 置信度损失：`BCE(confidence, 0) × 0.3`（目标：无水印时置信度趋近 0）

这种负样本训练策略使解码器学会区分有水印和无水印图像，避免误检。

---

## 编码器架构

### ResidualBlock（残差块）

```
输入 (B, C, H, W)
  → Conv2d(C, C, 3, pad=1) → BatchNorm2d(C) → ReLU(inplace=True)
  → Conv2d(C, C, 3, pad=1) → BatchNorm2d(C)
  → (+ 输入) → ReLU(inplace=True)
  → 输出 (B, C, H, W)
```

- 归一化方式：BatchNorm2d
- 激活函数：ReLU (inplace=True)
- 残差连接：逐元素相加

### JNDNetwork（JND 自适应嵌入强度网络）

```
输入 (B, 3, H, W)
  → Conv2d(3, 16, 3, pad=1) → ReLU                    # 浅层特征
  → Conv2d(16, 16, 3, pad=2, dilation=2) → ReLU       # 膨胀卷积，感受野 5×5
  → Conv2d(16, 1, 1) → Sigmoid                        # 输出 [0,1] 掩膜
  → 输出 (B, 1, H, W)
```

- 参数量：约 2,785
- 膨胀卷积 dilation=2：感受野从 3×3 扩大到 5×5，不增加参数量

### FrequencyFusionBlock（频域融合块）

```
输入1: dwt_coeff (B, C, H, W)    输入2: watermark (B, 3, H, W)

水印编码路径:
  watermark → Conv2d(3, C, 3, pad=1) → BN(C) → ReLU
            → ResidualBlock(C) → ResidualBlock(C) → wm_feat (B, C, H, W)

注意力路径:
  [dwt_coeff; wm_feat] (B, 2C, H, W)
  → Conv2d(2C, C//4, 1) → ReLU → Conv2d(C//4, C, 1) → Sigmoid → attn (B, C, H, W)

融合路径:
  [dwt_coeff; wm_feat] (B, 2C, H, W)
  → Conv2d(2C, C, 3, pad=1) → BN(C) → ReLU
  → Conv2d(C, C, 3, pad=1) → BN(C) → fused (B, C, H, W)

输出: dwt_coeff + attn × fused    (注意力加权残差融合)
```

### WatermarkEncoder（主编码器）

**构造参数**：`image_channels=3, watermark_channels=3, hidden_dim=64, wavelet='haar', levels=2, block_size=64, overlap=0`

**子模块列表**：

| 子模块 | 结构 | 说明 |
|--------|------|------|
| `dwt` / `idwt` | DWT2D / IDWT2D | Haar 小波，2 级分解 |
| `fft` / `ifft` | FFT2D / IFFT2D | 2D 傅里叶变换 |
| `pre_conv` | Conv2d(3,64,3,pad=1) → BN(64) → ReLU | 预处理网络 |
| `fusion_blocks['ll']` | FrequencyFusionBlock(64) | LL 子带融合 |
| `fusion_blocks['lh_1']` | FrequencyFusionBlock(64) | LH 第 1 级融合 |
| `fusion_blocks['hl_1']` | FrequencyFusionBlock(64) | HL 第 1 级融合 |
| `fusion_blocks['hh_1']` | FrequencyFusionBlock(64) | HH 第 1 级融合 |
| `fusion_blocks['lh_2']` | FrequencyFusionBlock(64) | LH 第 2 级融合 |
| `fusion_blocks['hl_2']` | FrequencyFusionBlock(64) | HL 第 2 级融合 |
| `fusion_blocks['hh_2']` | FrequencyFusionBlock(64) | HH 第 2 级融合 |
| `fusion_blocks['fft']` | FrequencyFusionBlock(64) | FFT 幅度谱融合 |
| `post_conv` | Conv2d(64,64,3,pad=1)→BN→ReLU→Conv2d(64,3,3,pad=1) | 后处理网络 |
| `jnd_net` | JNDNetwork(3) | JND 掩膜生成 |
| `watermark_enhance` | Conv2d(3,16,3,pad=1)→ReLU→Conv2d(16,3,3,pad=1)→Tanh | 水印增强网络 |

**完整前向传播流程**：

1. **JND 掩膜生成**：`jnd_mask = jnd_net(image)` — 生成像素级自适应嵌入强度掩膜
2. **水印平铺**：将 64×64 水印平铺到与载体图像相同尺寸
3. **水印增强**：`enhanced_watermark = watermark + 0.1 × watermark_enhance(watermark)` — 残差增强
4. **预处理**：`feat = pre_conv(image)` — 提取图像特征
5. **DWT 多级分解**：对 feat 进行 2 级 Haar 分解，得到 LL₂/LH₂/HL₂/HH₂/LH₁/HL₁/HH₁ 共 7 个子带
6. **DWT 融合**：
   - LL 子带：`ll_merged = ll + jnd_ll × 0.1 × (ll_embedded - ll)` — 低强度保护画质
   - Detail 子带：`lh_merged = lh + jnd_subband × level_factor × (lh_embedded - lh)`
   - 外层 (level_idx=1) level_factor=1.0，内层 level_factor=0.8
7. **IDWT 重构**：`feat_reconstructed = idwt(fused_coeffs)`
8. **FFT 嵌入路径**：
   - 计算幅度谱和相位谱
   - 使用 FrequencyFusionBlock 融合 FFT 幅度特征
   - 创建中频掩码（半径 0.1~0.5）
   - `mag_merged = mag + jnd_fft × radius_mask × 0.5 × (mag_embedded - mag)`
   - IFFT 重构
9. **双分支融合**：`feat_final = 0.5 × feat_reconstructed + 0.5 × feat_fft_reconstructed`
10. **后处理 + 残差学习**：`watermarked = clamp(block + tanh(residual) × 0.1 × jnd_mask, 0, 1)`

---

## 解码器架构

### SpatialTransformer (STN 空间变换网络)

**定位网络 (Localization Network)**：

```
输入 (B, 3, H, W)
  → Conv2d(3, 32, 7, stride=2, pad=3) → BN(32) → ReLU → MaxPool2d(2, stride=2)
  → Conv2d(32, 64, 5, pad=2) → BN(64) → ReLU → MaxPool2d(2, stride=2)
  → Conv2d(64, 128, 3, pad=1) → BN(128) → ReLU → AdaptiveAvgPool2d((4,4))
  → Flatten → (B, 2048)
```

**回归头 (Regression Head)**：

```
(B, 2048) → Linear(2048, 256) → ReLU → Dropout(0.2) → Linear(256, 6) → θ (B, 6)
```

**初始化**：
- 最后一层权重初始化为零
- 最后一层偏置初始化为 [1, 0, 0, 0, 1, 0]（恒等变换）

**前向传播**：
```
θ → reshape → (B, 2, 3) 仿射变换矩阵
grid = F.affine_grid(θ, x.size())    # 生成采样网格
x_rectified = F.grid_sample(x, grid)  # 双线性采样
```

### WatermarkDecoder（主解码器）

**构造参数**：`image_channels=3, watermark_channels=3, hidden_dim=64, wavelet='haar', levels=2, block_size=64, overlap=0`

**三分支架构**：

| 分支 | 输入 | 通道数 | 子模块 |
|------|------|--------|--------|
| **DWT 频域** | 所有子带拼接 (21 通道) | 64 | ConvBlock(21,64) → ConvBlock(64,64) → AttentionBlock(64) |
| **FFT 频域** | log(幅度谱) (3 通道) | 64 | ConvBlock(3,64) → ConvBlock(64,64) → AttentionBlock(64) |
| **空间域** | 原始图像 (3 通道) | 64 | ConvBlock(3,64) → ConvBlock(64,64) → AttentionBlock(64) |

**DWT 频域分支输入说明**：2 级分解产生 7 个子带（LL₂, LH₂, HL₂, HH₂, LH₁, HL₁, HH₁），每个子带 3 通道，resize 到统一尺寸后拼接为 21 通道。

**融合与重建**：

```
[DWT_feat; FFT_feat; Spatial_feat] (B, 192, H, W)
  → ConvBlock(192, 64) → ConvBlock(64, 64) → fused (B, 64, H, W)
  → ConvBlock(64, 64) → ConvBlock(64, 32) → Conv2d(32, 3, 3, pad=1) → Sigmoid
  → watermark (B, 3, 64, 64)
```

**置信度预测头**：

```
fused (B, 64, H, W)
  → AdaptiveAvgPool2d(1) → Flatten → (B, 64)
  → Linear(64, 128) → ReLU → Dropout(0.3)
  → Linear(128, 1) → Sigmoid → confidence (B, 1)
```

### MultiScaleDecoder（多尺度解码器）

```
3 个 WatermarkDecoder 实例，分别处理:
  - Scale 0: 原始尺寸
  - Scale 1: 下采样 2×
  - Scale 2: 下采样 4×

加权融合:
  [wm₀; wm₁; wm₂] (B, 9, 64, 64)
  → Conv2d(9, 64, 3, pad=1) → ReLU → Conv2d(64, 3, 3, pad=1) → Sigmoid → fused_watermark

置信度: 3 个置信度的平均值
```

---

## 攻击模拟器

### 可微分 JPEG 模拟 (DiffJPEG)

**完整 JPEG 管线**：

```
RGB → RGB2YCbCr → Pad(8 的倍数) → DCT8×8 → 量化(STE_round) → 反量化 → IDCT8×8 → YCbCr2RGB → Crop
```

**关键子模块**：

| 子模块 | 实现细节 |
|--------|----------|
| **RGB2YCbCr** | 矩阵乘法：`x × 255 → matmul(matrixᵀ) + shift`，matrix 为标准 ITU-R BT.601 转换矩阵 |
| **YCbCr2RGB** | 逆变换：`matmul(matrixᵀ) - shift → clamp(x/255, 0, 1)` |
| **DCT8×8** | `x - 128 → reshape(B,C,H//8,W//8,8,8) → T × x × Tᵀ`，T 为 DCT 基矩阵 |
| **IDCT8×8** | `Tᵀ × x × T → reshape → + 128` |
| **STE_round** | 前向 `round()`，反向梯度直通 |

**量化矩阵**：
- Y 通道：标准 JPEG 亮度量化表
- CbCr 通道：标准 JPEG 色度量化表
- 质量因子计算：`Q < 50 → scale = 5000/Q`；`Q ≥ 50 → scale = 200 - 2×Q`

### 攻击类型

| 攻击类型 | 参数范围 | 实现方式 |
|----------|----------|----------|
| **高斯模糊** | kernel_size: {3,5,7}, sigma: [0.5, 2.0] | `TF.gaussian_blur` |
| **高斯噪声** | std: [0.01, 0.05] | `x + randn × std` |
| **JPEG 压缩** | quality: [50, 90] | DiffJPEG 可微分模拟 |
| **随机裁剪** | scale: [0.7, 0.95] | 裁剪后右下角填 0 |
| **随机旋转** | angle: [-15°, 15°] | `F.affine_grid + F.grid_sample` |
| **颜色抖动** | brightness: [0.8, 1.2], contrast: [0.8, 1.2] | 亮度和对比度调整 |
| **随机遮挡** | mask_size: [H//8, H//4] | 矩形区域置零 |
| **组合攻击** | 随机选 2-3 种 | 顺序叠加 |

- **攻击概率**：训练时以 `prob=0.5` 概率触发攻击
- **渐进策略**：训练后半段 (epoch > num_epochs//2) 自动开启组合攻击

---

## 频域变换模块

### DWT2D（2D 离散小波变换）

**Haar 小波精确实现**（无滤波器误差）：

```python
x00 = x[:, :, 0::2, 0::2]  # 偶行偶列
x01 = x[:, :, 0::2, 1::2]  # 偶行奇列
x10 = x[:, :, 1::2, 0::2]  # 奇行偶列
x11 = x[:, :, 1::2, 1::2]  # 奇行奇列

LL = (x00 + x01 + x10 + x11) / 2.0
LH = (x00 - x01 + x10 - x11) / 2.0
HL = (x00 + x01 - x10 - x11) / 2.0
HH = (x00 - x01 - x10 + x11) / 2.0
```

**非 Haar 小波**：使用 pywt 获取滤波器系数，构建 2D 滤波器后用 `F.conv2d(stride=2, groups=C)` 实现

**奇数尺寸处理**：反射填充 `F.pad(x, ..., mode='reflect')`

**多级分解输出格式**：`[LL_n, (LH_n,HL_n,HH_n), ..., (LH_1,HL_1,HH_1)]`

### IDWT2D（2D 逆离散小波变换）

**Haar 小波精确重构**：

```python
res[:,:,0::2,0::2] = (LL + LH + HL + HH) / 2.0
res[:,:,0::2,1::2] = (LL - LH + HL - HH) / 2.0
res[:,:,1::2,0::2] = (LL + LH - HL - HH) / 2.0
res[:,:,1::2,1::2] = (LL - LH - HL + HH) / 2.0
```

**非 Haar 小波**：使用 `F.conv_transpose2d(stride=2, groups=C)` 实现转置卷积重构

### FFT2D / IFFT2D

**FFT2D**：

```python
fft = torch.fft.fft2(x, norm='ortho')        # 正交归一化 FFT
fft_shifted = torch.fft.fftshift(fft)          # 低频移到中心
magnitude = torch.abs(fft_shifted)              # 幅度谱
phase = torch.angle(fft_shifted)                # 相位谱
```

**IFFT2D**：

```python
fft_shifted = magnitude × cos(phase) + i × magnitude × sin(phase)  # 复数重构
fft = torch.fft.ifftshift(fft_shifted)          # 逆移位
x_reconstructed = torch.real(torch.fft.ifft2(fft, norm='ortho'))   # 逆 FFT 取实部
```

---

## 损失函数

### 综合损失

```
L_total = λ_image × L_image + λ_watermark × L_watermark + λ_sync × L_sync
        + λ_confidence × L_confidence + λ_perceptual × L_perceptual
        + λ_stn × L_stn + λ_ecc × L_ecc
```

### 各损失项详细说明

| 损失项 | 权重 λ | 计算方式 | 说明 |
|--------|--------|----------|------|
| **L_image** | 1.0 | MSE(watermarked, original) | 图像失真损失，保证含水印图像与原图的相似性 |
| **L_watermark** | 1.0 | 0.5 × MSE + 0.5 × BCE | 水印提取损失，MSE 关注像素级精度，BCE 关注二值化后的分类精度 |
| **L_sync** | 0.5 | 无攻击时 = L_watermark；有攻击时 = max(0, 0.1 - L_watermark) | 同步损失，保证攻击后仍可提取水印 |
| **L_confidence** | 0.3 | BCE(confidence, target_conf) | 置信度损失，target 基于 NC>0.8 |
| **L_perceptual** | 0.1 | VGG16 多层特征 MSE | 感知损失，提升视觉质量 |
| **L_stn** | 0.01 | MSE(θ, identity_matrix) | STN 对齐损失，约束变换趋近恒等 |
| **L_ecc** | 0.5 | 加权 MSE（ECC 位权重 5.0，普通位 1.0） | ECC 引导损失，重点优化关键区域 |

### 感知损失 (PerceptualLoss)

- **预训练模型**：VGG16 (ImageNet)
- **特征层**：relu1_2 (idx=3), relu2_2 (idx=8), relu3_3 (idx=15)
- **各层权重**：均为 1.0
- **VGG 参数冻结**：`requires_grad = False`，不更新 VGG 权重

### STN 对齐损失 (STNAlignmentLoss)

```
identity = [[1, 0, 0], [0, 1, 0]]
L_stn = MSE(θ, identity)
```

约束 STN 在无几何攻击时保持恒等变换，避免不必要的图像扭曲。

### ECC 引导损失 (ECCGuidanceLoss)

```
weights = 1.0 + mask × 4.0    # ECC 位权重 5.0，普通位权重 1.0
L_ecc = mean(weights × (pred - target)²)
```

ECC 关键区域（图像顶部 1/4）的提取误差被放大 5 倍，确保纠错编码位的高精度提取。

### 其他损失类

| 类名 | 用途 |
|------|------|
| **ConfidenceLoss** | BCE 损失，训练解码器预测水印存在概率 |
| **ContrastiveLoss** | 对比损失 (margin=1.0)，区分有/无水印图像 |

---

## 超参数配置

### 完整超参数表

#### 数据路径

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `data_dir` | `"data"` | 数据根目录 |
| `train_image_dir` | `"data/train/images"` | 训练图像目录 |
| `train_watermark_dir` | `"data/train/watermarks"` | 训练水印目录 |
| `val_image_dir` | `"data/val/images"` | 验证图像目录 |
| `val_watermark_dir` | `"data/val/watermarks"` | 验证水印目录 |
| `test_image_dir` | `"data/test/images"` | 测试图像目录 |
| `test_watermark_dir` | `"data/test/watermarks"` | 测试水印目录 |
| `num_workers` | `4` | 数据加载线程数 |

#### 图像尺寸

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `image_size` | `150` | 载体图像尺寸 |
| `watermark_size` | `64` | 水印图像尺寸 |
| `overlap` | `0` | 分块重叠区域 |

#### 训练参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `batch_size` | `4` | 批大小 |
| `num_epochs` | `30` | 训练轮数 |
| `learning_rate` | `1e-4` | 初始学习率 |
| `weight_decay` | `1e-5` | 权重衰减 |
| `hidden_dim` | `128` | 隐藏层维度 |
| `num_scales` | `3` | 多尺度训练层数 |
| `lr_step` | `30` | 学习率衰减周期 |
| `lr_gamma` | `0.5` | 学习率衰减因子 |
| `use_multiscale_decoder` | `True` | 是否使用多尺度解码器 |

#### 频域参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `dft_radius_min` | `0.1` | DFT 嵌入半径最小值（归一化 0-1） |
| `dft_radius_max` | `0.5` | DFT 嵌入半径最大值（归一化 0-1） |
| `dwt_wavelet` | `"haar"` | 小波基 |
| `dwt_level` | `1` | 分解层数 |

#### 攻击参数

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `attack_prob` | `0.5` | 攻击概率 |

#### 损失权重

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `lambda_image` | `1.0` | 图像失真损失权重 |
| `lambda_watermark` | `1.0` | 水印提取损失权重 |
| `lambda_sync` | `0.5` | 同步损失权重 |
| `lambda_confidence` | `0.3` | 置信度损失权重 |
| `lambda_perceptual` | `0.1` | 感知损失权重 |
| `lambda_stn` | `0.01` | STN 对齐损失权重 |
| `lambda_ecc` | `0.5` | ECC 引导损失权重 |

#### 评估阈值

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `psnr_threshold` | `35.0` | PSNR 阈值 |
| `nc_threshold` | `0.9` | NC 阈值 |
| `ber_threshold` | `0.1` | BER 阈值 |
| `ssim_threshold` | `0.9` | SSIM 阈值 |

#### 继续训练

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| `resume_training` | `True` | 是否开启继续训练 |
| `resume_checkpoint` | `"checkpoints/latest.pth"` | 继续训练检查点路径 |

### 超参数选择理由

| 超参数 | 值 | 选择理由 |
|--------|-----|----------|
| `hidden_dim` | 128 | 平衡表达能力与计算开销，128 维足以捕获水印特征，同时保持模型轻量 |
| `num_scales` | 3 | 覆盖 1×/2×/4× 缩放范围，足以应对常见缩放攻击 |
| `learning_rate` | 1e-4 | 深度学习常用保守学习率，配合 Adam 优化器稳定收敛 |
| `batch_size` | 4 | 受限于 GPU 显存（含 VGG16 感知损失），4 为单卡最大可行值 |
| `dwt_wavelet` | haar | 计算高效（仅需加减法），精确重构，适合可微分实现 |
| `dft_radius` | 0.1~0.5 | 中频区域兼顾鲁棒性（不被压缩破坏）与隐蔽性（不影响画质） |
| `lambda_stn` | 0.01 | STN 损失权重极小，仅作为正则化约束，避免过度约束 STN |
| `lambda_perceptual` | 0.1 | 感知损失权重适中，辅助提升视觉质量但不主导训练 |
| `attack_prob` | 0.5 | 50% 概率触发攻击，平衡有/无攻击场景的训练 |

---

## 训练策略

### 优化器与调度器

| 项目 | 设置 |
|------|------|
| **优化器** | Adam (lr=1e-4, weight_decay=1e-5) |
| **学习率调度** | StepLR (step_size=30, gamma=0.5) — 每 30 轮学习率减半 |
| **梯度裁剪** | clip_grad_norm_(max_norm=1.0) — 防止梯度爆炸 |

### 训练流程

```
每个 Epoch:
  1. 训练阶段 (model.train()):
     - 前向传播: 编码 → 攻击 → STN → 解码
     - 组合攻击: epoch > num_epochs//2 时自动开启
     - 计算综合损失 (7 项加权)
     - 每 5 个 batch 添加无水印样本训练:
       * 随机水印编码 → 解码 → BCE(confidence, 0) × 0.3
     - 梯度裁剪: clip_grad_norm_(max_norm=1.0)

  2. 验证阶段 (model.eval(), no_attack=True):
     - 计算 PSNR, SSIM, NC, BER

  3. 学习率调整: scheduler.step()

  4. 保存检查点:
     - latest.pth: 每轮保存
     - best.pth: NC 提升时保存
     - epoch_N.pth: 每 5 轮保存
```

### 渐进攻击策略

训练采用渐进式攻击策略，前半段仅使用单一攻击，后半段开启组合攻击：

- **前半段 (epoch ≤ num_epochs//2)**：每次随机选择 1 种攻击
- **后半段 (epoch > num_epochs//2)**：每次随机选择 2-3 种攻击叠加

这种策略使模型先学会应对单一攻击，再逐步适应更复杂的组合攻击，避免训练初期攻击过强导致训练不稳定。

### 继续训练

- 从 `checkpoints/latest.pth` 恢复模型、优化器、调度器状态
- 恢复 epoch 编号继续训练

---

## 数据处理

### WatermarkDataset 水印处理流程

1. 加载载体图像（保持原始尺寸或 resize 到 image_size）
2. 随机选择水印图像
3. 水印填充为正方形（白色背景居中）
4. Resize 水印到 64×64（LANCZOS 插值）
5. 转为 Tensor [0,1]

### 数据增强策略

仅对载体图像进行数据增强（PIL 阶段）：

| 增强方法 | 概率 | 参数 |
|----------|------|------|
| 随机水平翻转 | 50% | - |
| 随机垂直翻转 | 50% | - |
| 随机旋转 | 50% | {90°, 180°, 270°} |
| 随机裁剪 | 70% | scale: [0.8, 1.0]，裁剪后 resize 回原尺寸 |
| 随机高斯模糊 | 30% | sigma: [0.05, 1.0] |
| 亮度调整 | 50% | factor: [0.8, 1.2] |
| 对比度调整 | 50% | factor: [0.8, 1.2] |
| 饱和度调整 | 50% | factor: [0.8, 1.2] |
| 色调调整 | 50% | factor: [-0.1, 0.1] |

### 自定义 Transform

| Transform | 功能 |
|-----------|------|
| **RandomAttack** | 随机攻击模拟（blur/noise/jpeg/crop/rotate/color），prob=0.5 |
| **ResizeAndTile** | 保持宽高比 resize 后循环平铺填充到指定尺寸 |
| **ResizeMultipleOf** | Resize 到指定倍数的尺寸（用于适配 DWT） |

---

## 评估指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **PSNR** | `20×log₁₀(max_val) - 10×log₁₀(MSE)` | 峰值信噪比，衡量含水印图像与原图的相似度 |
| **SSIM** | skimage.metrics.structural_similarity | 结构相似性，衡量感知质量 (channel_axis=2) |
| **NC** | `Σ(wm₁×wm₂) / √(Σwm₁² × Σwm₂²)` | 归一化相关系数，衡量水印提取精度（不二值化） |
| **BER** | `mean(|bin(wm₁) - bin(wm₂)|)` | 误码率，阈值 0.5 二值化后计算 |

**MetricsTracker**：追踪 PSNR/SSIM/NC/BER/Loss 的历史值和平均值，用于训练监控和最佳模型选择。

---

## 水印工具

### Arnold 置乱 (ArnoldScrambler)

- **正变换**：`x' = (x + y) mod N, y' = (x + 2y) mod N`
- **逆变换**：`x = (2x' - y') mod N, y = (-x' + y') mod N`
- 向量化实现（meshgrid），支持 numpy 和 torch.Tensor
- 要求输入为正方形图像

### 密钥置乱 (KeyScrambler)

- 基于 Python `random.seed(key)` 的随机置乱
- 支持一维/二维数据

### Hamming(7,4) 纠错编码 (HammingCoder)

- 4 位数据 → 7 位码字，可纠正 1 位错误
- 支持位流分组编码/解码

### Reed-Solomon 纠错编码 (ReedSolomonCoder)

- 默认 RS(255, 223)，纠错能力 t=16
- 基于 GF(2⁸)，原多项式 `x⁸ + x⁴ + x³ + x² + 1` (0x11D)
- 解码依赖 `reedsolo` 库，无则退化为仅返回信息位

### 水印修复 (ImageRepairer)

| 方法 | 实现 |
|------|------|
| **denoise** | 中值滤波 (cv2.medianBlur, ksize=3) |
| **sharpen** | 锐化算子 [[-1,-1,-1],[-1,9,-1],[-1,-1,-1]] |
| **binarize_otsu** | Otsu 自适应二值化 |
| **morphological_clean** | 开运算 + 闭运算 (2×2 kernel) |

---

## 性能指标

本项目在优化后达到了行业领先的盲水印提取水平，以下是与传统 DWT 方法的对比：

| 评估指标 | 纯 DWT 方法 | **StegoMark (本项目)** |
| :--- | :--- | :--- |
| **PSNR (图像质量)** | 40.31 dB | **37.33 dB** |
| **NC (无攻击提取)** | 0.80 | **0.8731** |
| **NC (JPEG 压缩 Q=50)** | 0.55 | **0.8705** |
| **NC (高斯噪声 std=0.05)** | 0.45 | **0.9088** |
| **NC (旋转 15°)** | < 0.1 | **0.8692** |

### 极限鲁棒性 (Extreme Robustness)

即使在图像质量严重受损的情况下，StegoMark 依然能保持极高的提取率：

- **高强度噪声 (std=0.2)**: NC = **0.8463**
- **重度裁剪 (保留 40%)**: NC = **0.9062**
- **大幅度旋转 (45°)**: NC = **0.9029**

---

## 项目结构

```
StegoMark/
├── data/                           # 数据集目录
│   ├── train/                      # 训练集
│   │   ├── images/                 # 载体图像
│   │   └── watermarks/             # 水印图像
│   ├── val/                        # 验证集
│   └── test/                       # 测试集
├── src/                            # 源代码
│   ├── config.py                   # 配置文件（所有超参数定义）
│   ├── train.py                    # 训练脚本
│   ├── models/                     # 模型定义
│   │   ├── encoder.py              # WatermarkEncoder (DWT+FFT双频域编码器)
│   │   ├── decoder.py              # WatermarkDecoder + MultiScaleDecoder + STN
│   │   ├── attack_simulator.py     # AttackSimulator (含DiffJPEG)
│   │   └── watermark_net.py        # WatermarkNet (完整网络封装)
│   ├── dwt/                        # DWT 变换模块
│   │   └── dwt_transform.py        # DWT2D / IDWT2D
│   ├── fft/                        # FFT 变换模块
│   │   └── fft_transform.py        # FFT2D / IFFT2D
│   ├── data/                       # 数据处理
│   │   ├── dataset.py              # WatermarkDataset
│   │   └── transforms.py           # 自定义 Transform
│   └── utils/                      # 工具函数
│       ├── metrics.py              # PSNR / SSIM / NC / BER
│       ├── losses.py               # 7 项损失函数
│       ├── visualizer.py           # 可视化工具
│       └── watermark_tools.py      # Arnold置乱 / ECC编码 / 水印修复
├── checkpoints/                    # 模型检查点
│   ├── best.pth                    # 最佳模型
│   ├── latest.pth                  # 最新模型
│   └── best_converted.pth          # 转换后的最佳模型
├── outputs/                        # 输出结果
├── demo.py                         # 演示脚本
├── extreme_robustness.py           # 极限鲁棒性测试脚本
├── convert_ckpt.py                 # 检查点转换脚本
├── requirements.txt                # 依赖列表
└── README.md                       # 项目说明
```

---

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：

```
torch>=1.12.0
torchvision>=0.13.0
numpy>=1.21.0
opencv-python>=4.5.0
Pillow>=9.0.0
PyWavelets>=1.3.0
tqdm>=4.62.0
matplotlib>=3.5.0
scikit-image>=0.19.0
tensorboard>=2.8.0
```

---

## 快速开始

### 1. 运行演示

运行完整演示脚本（包含嵌入、提取和鲁棒性测试）：

```bash
python demo.py --checkpoint checkpoints/best_converted.pth
```

### 2. 极限鲁棒性测试

运行专门的极限攻击测试脚本：

```bash
python extreme_robustness.py
```

---

## 注意事项

1. **模型兼容性**：如使用旧版检查点，请确保运行 `convert_ckpt.py` 进行权重名称映射。
2. **硬件要求**：建议使用支持 CUDA 的 GPU 以获得最佳推理性能。

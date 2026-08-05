import torch
import torch.nn as nn
import torch.nn.functional as F
from ..config import config
from ..dwt import DWT2D, IDWT2D
from ..fft import FFT2D, IFFT2D


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out


class JNDNetwork(nn.Module):
    """
    轻量级 JND (Just Noticeable Difference) 网络
    用于生成像素级的自适应嵌入强度图，反映图像的纹理特征。
    高纹理区域的 JND 值较高，平滑区域的 JND 值较低。
    """
    def __init__(self, in_channels=3):
        super(JNDNetwork, self).__init__()
        # 提取局部边缘和纹理特征
        self.conv1 = nn.Conv2d(in_channels, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=2, dilation=2) # 增大感受野
        self.conv3 = nn.Conv2d(16, 1, 1) # 输出单通道掩膜
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        """
        输入: x (B, 3, H, W)
        输出: mask (B, 1, H, W) 嵌入强度掩膜
        """
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        mask = self.sigmoid(self.conv3(out))
        return mask


class FrequencyFusionBlock(nn.Module):
    """频域融合块 - 将水印特征融合到DWT系数"""
    
    def __init__(self, channels, watermark_channels=1):
        super(FrequencyFusionBlock, self).__init__()
        # 水印特征提取
        self.watermark_encoder = nn.Sequential(
            nn.Conv2d(watermark_channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            ResidualBlock(channels),
            ResidualBlock(channels),
        )
        
        # 融合网络
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, dwt_coeff, watermark):
        """
        dwt_coeff: DWT系数 (B, C, H, W)
        watermark: 水印图像 (B, 1, H, W)
        返回: 融合后的系数 (B, C, H, W)
        """
        # 提取水印特征
        wm_feat = self.watermark_encoder(watermark)
        
        # 拼接特征
        combined = torch.cat([dwt_coeff, wm_feat], dim=1)
        
        # 计算注意力权重
        attn = self.attention(combined)
        
        # 融合
        fused = self.fusion(combined)
        
        # 残差连接 + 注意力加权
        output = dwt_coeff + attn * fused
        
        return output


class WatermarkEncoder(nn.Module):
    """水印编码器 - 将水印嵌入到载体图像（分块处理版本）"""
    
    def __init__(
        self,
        image_channels: int = 3,
        watermark_channels: int = 1,
        hidden_dim: int = 64,
        wavelet: str = 'haar',
        levels: int = 2,  # 默认2级
        block_size: int = config.watermark_size,
        overlap: int = config.overlap,  # 重叠区域大小
        use_fft: bool = True,
        use_dwt: bool = True,
        use_jnd: bool = True
    ):
        super(WatermarkEncoder, self).__init__()

        self.image_channels = image_channels
        self.watermark_channels = watermark_channels
        self.hidden_dim = hidden_dim
        self.levels = levels
        self.block_size = block_size
        self.overlap = overlap
        # 模块开关（消融实验用，默认 True 保持向后兼容）
        self.use_fft = use_fft
        self.use_dwt = use_dwt
        self.use_jnd = use_jnd
        
        # DWT变换
        self.dwt = DWT2D(wavelet, levels)
        self.idwt = IDWT2D(wavelet, levels)
        
        # FFT变换
        self.fft = FFT2D()
        self.ifft = IFFT2D()
        
        # 预处理网络
        self.pre_conv = nn.Sequential(
            nn.Conv2d(image_channels, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        # 多级频域融合块
        self.fusion_blocks = nn.ModuleDict()
        self.fusion_blocks['ll'] = FrequencyFusionBlock(hidden_dim, watermark_channels)
        for i in range(1, levels + 1):
            self.fusion_blocks[f'lh_{i}'] = FrequencyFusionBlock(hidden_dim, watermark_channels)
            self.fusion_blocks[f'hl_{i}'] = FrequencyFusionBlock(hidden_dim, watermark_channels)
            self.fusion_blocks[f'hh_{i}'] = FrequencyFusionBlock(hidden_dim, watermark_channels)
        
        self.fusion_blocks['fft'] = FrequencyFusionBlock(hidden_dim, watermark_channels)
        
        # 后处理网络
        self.post_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, image_channels, 3, padding=1),
        )
        
        # JND 自适应嵌入强度掩膜生成器
        self.jnd_net = JNDNetwork(image_channels)
        
        # 水印增强网络 - 提高水印的鲁棒性
        self.watermark_enhance = nn.Sequential(
            nn.Conv2d(watermark_channels, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, watermark_channels, 3, padding=1),
            nn.Tanh()
        )
    
    def extract_blocks(self, image):
        """
        将图像分块提取，带重叠区域
        
        输入: image (B, C, H, W)
        输出: blocks 列表, block_positions 列表, 原始尺寸
        """
        b, c, h, w = image.shape
        block_size = self.block_size
        overlap = self.overlap
        stride = block_size - overlap  # 步长 = 块大小 - 重叠
        
        blocks = []
        block_positions = []
        
        # 计算需要多少块才能覆盖整个图像
        n_h = (h - overlap + stride - 1) // stride
        n_w = (w - overlap + stride - 1) // stride
        
        for i in range(n_h):
            for j in range(n_w):
                # 计算块的起始位置
                start_h = i * stride
                start_w = j * stride
                
                # 确保不超出图像边界
                end_h = min(start_h + block_size, h)
                end_w = min(start_w + block_size, w)
                
                # 如果块大小不足，进行填充
                if end_h - start_h < block_size or end_w - start_w < block_size:
                    # 提取当前区域
                    block = image[:, :, start_h:end_h, start_w:end_w]
                    # 填充到标准块大小
                    block = F.pad(block, (0, block_size - (end_w - start_w), 
                                         0, block_size - (end_h - start_h)))
                else:
                    block = image[:, :, start_h:end_h, start_w:end_w]
                
                blocks.append(block)
                block_positions.append((start_h, start_w, end_h, end_w))
        
        return blocks, block_positions, (h, w)
    
    def embed_watermark_in_block(self, block, watermark, jnd_mask):
        """
        在单个块中嵌入水印 (多级频域融合 + JND 自适应强度)
        
        输入: 
            block: 图像块 (B, C, block_size, block_size)
            watermark: 水印图像 (B, 1, H, W)
            jnd_mask: JND 掩膜块 (B, 1, block_size, block_size)
        输出: 含水印的块
        """
        b, c, h, w = block.shape
        
        # 增强水印 - 提高鲁棒性
        enhanced_watermark = watermark + 0.1 * self.watermark_enhance(watermark)
        enhanced_watermark = torch.clamp(enhanced_watermark, 0, 1)

        # 预处理
        feat = self.pre_conv(block)

        # === DWT 嵌入分支（可通过 use_dwt 开关禁用） ===
        if self.use_dwt:
            # 1. DWT多级分解
            coeffs_list = self.dwt(feat)
            # coeffs_list: [LL_n, (LH_n, HL_n, HH_n), ..., (LH_1, HL_1, HH_1)]

            # 融合过程
            fused_coeffs = []

            # 处理LL子带 (最深层)
            ll = coeffs_list[0]
            wm_ll = F.interpolate(enhanced_watermark, size=ll.shape[-2:], mode='bilinear', align_corners=False)
            jnd_ll = F.interpolate(jnd_mask, size=ll.shape[-2:], mode='bilinear', align_corners=False)

            ll_embedded = self.fusion_blocks['ll'](ll, wm_ll)
            # LL子带使用较低强度以保护画质，但仍受 JND 调节
            ll_merged = ll + jnd_ll * config.embedding_base_strength * (ll_embedded - ll)
            fused_coeffs.append(ll_merged)

            # 处理Detail子带
            details = coeffs_list[1:]
            num_levels = len(details)
            for i, (lh, hl, hh) in enumerate(details):
                level_idx = num_levels - i # 1为最外层，num_levels为最内层

                # Resize水印和JND掩膜
                subband_size = lh.shape[-2:]
                wm_lh = F.interpolate(enhanced_watermark, size=subband_size, mode='bilinear', align_corners=False)
                wm_hl = F.interpolate(enhanced_watermark, size=subband_size, mode='bilinear', align_corners=False)
                wm_hh = F.interpolate(enhanced_watermark, size=subband_size, mode='bilinear', align_corners=False)

                jnd_subband = F.interpolate(jnd_mask, size=subband_size, mode='bilinear', align_corners=False)

                # 融合
                lh_embedded = self.fusion_blocks[f'lh_{level_idx}'](lh, wm_lh)
                hl_embedded = self.fusion_blocks[f'hl_{level_idx}'](hl, wm_hl)
                hh_embedded = self.fusion_blocks[f'hh_{level_idx}'](hh, wm_hh)

                # 根据层级调整强度，外层更鲁棒但影响画质，内层更隐蔽
                level_factor = 1.0 if level_idx == 1 else 0.8
                current_strength = jnd_subband * level_factor * config.embedding_base_strength

                lh_merged = lh + current_strength * (lh_embedded - lh)
                hl_merged = hl + current_strength * (hl_embedded - hl)
                hh_merged = hh + current_strength * (hh_embedded - hh)

                fused_coeffs.append((lh_merged, hl_merged, hh_merged))

            # IDWT多级重构
            feat_reconstructed = self.idwt(fused_coeffs)

            # 裁剪 DWT 重构结果到原始特征尺寸 (解决奇数尺寸导致的填充问题)
            feat_reconstructed = feat_reconstructed[:, :, :h, :w]
        else:
            # 禁用 DWT 分支：直接使用原始特征
            feat_reconstructed = feat

        # === FFT 嵌入分支（可通过 use_fft 开关禁用） ===
        if self.use_fft:
            # 2. FFT嵌入路径
            # 计算幅度谱和相位谱
            mag, phase = self.fft(feat)

            # 水印嵌入幅度谱 (针对中频区域)
            wm_fft = F.interpolate(enhanced_watermark, size=mag.shape[-2:], mode='bilinear', align_corners=False)
            jnd_fft = F.interpolate(jnd_mask, size=mag.shape[-2:], mode='bilinear', align_corners=False)

            # 使用 FrequencyFusionBlock 融合 FFT 幅度特征
            mag_embedded = self.fusion_blocks['fft'](mag, wm_fft)

            # 创建幅度掩码，限制在指定半径的中频区域嵌入
            b, c, h_fft, w_fft = mag.shape
            y = torch.linspace(-1, 1, h_fft, device=mag.device).view(-1, 1).repeat(1, w_fft)
            x = torch.linspace(-1, 1, w_fft, device=mag.device).view(1, -1).repeat(h_fft, 1)
            radius = torch.sqrt(x**2 + y**2)

            # 定义中频掩码 (归一化半径范围内)
            radius_mask = (radius >= config.dft_radius_min) & (radius <= config.dft_radius_max)
            radius_mask = radius_mask.float().unsqueeze(0).unsqueeze(0)

            # 合并 FFT 幅度特征，嵌入强度与 DWT 分支保持一致（系数 1.0，避免中频结构被过度修改）
            mag_merged = mag + jnd_fft * radius_mask * (config.embedding_base_strength * 1.0) * (mag_embedded - mag)

            # 逆 FFT 重构
            feat_fft_reconstructed = self.ifft(mag_merged, phase)
        else:
            # 禁用 FFT 分支：直接使用原始特征
            feat_fft_reconstructed = feat

        # 融合 DWT 和 FFT 两个分支的特征
        if self.use_dwt and self.use_fft:
            feat_final = 0.5 * feat_reconstructed + 0.5 * feat_fft_reconstructed
        elif self.use_dwt:
            feat_final = feat_reconstructed
        elif self.use_fft:
            feat_final = feat_fft_reconstructed
        else:
            feat_final = feat
        
        # 裁剪到原始尺寸
        feat_final = feat_final[:, :, :h, :w]
        
        # 后处理
        residual = self.post_conv(feat_final)
        
        # 基于 embedding_base_strength 的自适应残差，JND调节局部强度
        watermarked = torch.clamp(block + torch.tanh(residual) * config.embedding_base_strength * jnd_mask, 0, 1)
        
        return watermarked
    
    def merge_blocks(self, blocks, block_positions, original_size):
        """
        使用平滑融合技术将块拼接回原图
        
        输入:
            blocks: 含水印的块列表
            block_positions: 每个块的位置信息
            original_size: 原始图像尺寸 (H, W)
        输出: 拼接后的完整图像
        """
        h, w = original_size
        b = blocks[0].shape[0]
        c = blocks[0].shape[1]
        
        # 创建输出图像和权重图
        output = torch.zeros((b, c, h, w), device=blocks[0].device)
        weight_map = torch.zeros((b, 1, h, w), device=blocks[0].device)
        
        overlap = self.overlap
        
        for block, (start_h, start_w, end_h, end_w) in zip(blocks, block_positions):
            # 提取有效区域（去除填充）
            valid_h = end_h - start_h
            valid_w = end_w - start_w
            valid_block = block[:, :, :valid_h, :valid_w]
            
            # 创建权重掩码（平滑融合）
            mask = torch.ones((b, 1, valid_h, valid_w), device=block.device)
            
            # 在重叠区域应用渐变权重
            if overlap > 0:
                # 水平方向渐变
                if valid_w > overlap * 2:
                    # 左边缘渐变
                    mask[:, :, :, :overlap] *= torch.linspace(0, 1, overlap, device=block.device).view(1, 1, 1, -1)
                    # 右边缘渐变
                    mask[:, :, :, -overlap:] *= torch.linspace(1, 0, overlap, device=block.device).view(1, 1, 1, -1)
                
                # 垂直方向渐变
                if valid_h > overlap * 2:
                    # 上边缘渐变
                    mask[:, :, :overlap, :] *= torch.linspace(0, 1, overlap, device=block.device).view(1, 1, -1, 1)
                    # 下边缘渐变
                    mask[:, :, -overlap:, :] *= torch.linspace(1, 0, overlap, device=block.device).view(1, 1, -1, 1)
            
            # 将块添加到输出（加权）
            output[:, :, start_h:end_h, start_w:end_w] += valid_block * mask
            weight_map[:, :, start_h:end_h, start_w:end_w] += mask
        
        # 归一化（处理重叠区域的多次累加）
        output = output / (weight_map + 1e-8)
        
        return torch.clamp(output, 0, 1)
    
    def tile_watermark(self, watermark, target_size):
        """
        将 64x64 的水印平铺填充到目标尺寸 (H, W)
        
        输入: 
            watermark: (B, 1, 64, 64)
            target_size: (H, W)
        输出: 
            tiled_watermark: (B, 1, H, W)
        """
        b, c, h, w = watermark.shape
        target_h, target_w = target_size
        
        # 计算需要重复的次数
        repeat_h = (target_h + h - 1) // h
        repeat_w = (target_w + w - 1) // w
        
        # 平铺并裁剪
        tiled = watermark.repeat(1, 1, repeat_h, repeat_w)
        return tiled[:, :, :target_h, :target_w]

    def forward(self, image, watermark, return_jnd=False):
        """
        前向传播 - 全图连续嵌入版本 (解决边缘突变问题)
        
        输入:
            image: 载体图像 (B, 3, H, W)
            watermark: 水印图像 (B, 1, 64, 64)
            return_jnd: 是否返回 JND 掩膜
        输出:
            watermarked_image: 含水印图像 (B, 3, H, W)
            jnd_mask: (可选) JND 掩膜 (B, 1, H, W)
        """
        # 步骤1: 生成全图 JND 掩膜（若禁用 JND，则使用全 1 掩膜保持恒定嵌入强度）
        if self.use_jnd:
            jnd_mask = self.jnd_net(image)
        else:
            b, _, h, w = image.shape
            jnd_mask = torch.ones((b, 1, h, w), device=image.device, dtype=image.dtype)
        
        # 步骤2: 将 64x64 水印平铺到全图尺寸
        b, c, h, w = image.shape
        tiled_watermark = self.tile_watermark(watermark, (h, w))
        
        # 步骤3-5: 直接对全图进行 DWT 分解、频域融合和 IDWT 重构
        # 我们重用之前的 embed_watermark_in_block 逻辑，因为它本身就是卷积实现的，支持任意尺寸
        watermarked_image = self.embed_watermark_in_block(image, tiled_watermark, jnd_mask)
        
        if return_jnd:
            return watermarked_image, jnd_mask
        return watermarked_image


def test_encoder():
    """测试编码器 (全图平铺版本)"""
    # 创建编码器
    encoder = WatermarkEncoder(hidden_dim=64)
    encoder.eval()
    
    # 测试数据
    image = torch.randn(2, 3, 256, 256)
    watermark = torch.randn(2, 1, 64, 64)
    
    with torch.no_grad():
        # 全图平铺嵌入
        watermarked = encoder(image, watermark)
    
    print(f"输入图像形状: {image.shape}")
    print(f"输入水印形状: {watermark.shape}")
    print(f"含水印图像形状: {watermarked.shape}")
    
    # 计算差异
    diff = torch.abs(image - watermarked).mean()
    print(f"平均残差强度: {diff.item():.6f}")
    
    # 验证平铺逻辑
    tiled_wm = encoder.tile_watermark(watermark, (256, 256))
    print(f"平铺水印形状: {tiled_wm.shape}")
    # 检查第一个 64x64 块是否与原水印一致
    is_same = torch.allclose(tiled_wm[:, :, :64, :64], watermark)
    print(f"平铺对齐验证: {'通过' if is_same else '失败'}")


if __name__ == "__main__":
    test_encoder()
er()

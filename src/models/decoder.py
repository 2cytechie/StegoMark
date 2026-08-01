import torch
import torch.nn as nn
import torch.nn.functional as F
from ..config import config
from ..dwt import DWT2D, IDWT2D
from ..fft import FFT2D


class SpatialTransformer(nn.Module):
    """
    空间变换网络 (STN) 模块，用于纠正旋转、缩放和平移等几何畸变
    """
    def __init__(self, in_channels=3, hidden_dim=64):
        super(SpatialTransformer, self).__init__()
        
        # 定位网络 (Localization network)
        # 负责预测仿射变换矩阵的 6 个参数
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        # 回归头 (Regression head)
        self.fc_loc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(256, 6) # 2x3 仿射变换矩阵
        )

        # 初始化回归头，使其默认输出恒等变换
        # 仿射矩阵 [1, 0, 0]
        #          [0, 1, 0]
        self.fc_loc[-1].weight.data.zero_()
        self.fc_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        xs = self.localization(x)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x_rectified = F.grid_sample(x, grid, align_corners=False)

        return x_rectified, theta


class ConvBlock(nn.Module):
    """卷积块"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class AttentionBlock(nn.Module):
    """注意力块"""
    
    def __init__(self, channels):
        super(AttentionBlock, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        attn = self.attention(x)
        return x * attn


class WatermarkDecoder(nn.Module):
    """水印解码器 - 从含水印图像中提取水印（分块处理版本）"""
    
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
        use_dwt: bool = True
    ):
        super(WatermarkDecoder, self).__init__()

        self.image_channels = image_channels
        self.watermark_channels = watermark_channels
        self.hidden_dim = hidden_dim
        self.levels = levels
        self.block_size = block_size
        self.overlap = overlap
        # 模块开关（消融实验用，默认 True 保持向后兼容）
        self.use_fft = use_fft
        self.use_dwt = use_dwt
        
        # DWT变换
        self.dwt = DWT2D(wavelet, levels)
        self.idwt = IDWT2D(wavelet, levels)
        
        # FFT变换
        self.fft = FFT2D()
        
        # 频域特征提取网络 - 输入通道数为 image_channels * (3 * levels + 1)
        freq_in_channels = image_channels * (3 * levels + 1)
        self.freq_encoder = nn.Sequential(
            ConvBlock(freq_in_channels, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
            AttentionBlock(hidden_dim),
        )
        
        # 傅里叶域特征提取网络 (FFT幅度谱)
        self.fft_encoder = nn.Sequential(
            ConvBlock(image_channels, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
            AttentionBlock(hidden_dim),
        )
        
        # 空间域特征提取网络
        self.spatial_encoder = nn.Sequential(
            ConvBlock(image_channels, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
            AttentionBlock(hidden_dim),
        )
        
        # 三分支融合 (DWT + FFT + Spatial)
        self.fusion = nn.Sequential(
            ConvBlock(hidden_dim * 3, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )
        
        # 水印重建网络 - 输出64x64的灰度水印
        self.decoder = nn.Sequential(
            ConvBlock(hidden_dim, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim // 2),
            nn.Conv2d(hidden_dim // 2, watermark_channels, 3, padding=1),
            nn.Sigmoid()
        )
        
        # 置信度预测网络
        self.confidence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def extract_blocks(self, image, block_size=None, overlap=None):
        """
        将图像分块提取，带重叠区域（与编码器保持一致）
        
        输入: image (B, C, H, W)
        输出: blocks 列表, block_positions 列表
        """
        if block_size is None:
            block_size = self.block_size
        if overlap is None:
            overlap = self.overlap
            
        b, c, h, w = image.shape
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
    
    def merge_blocks(self, blocks, block_positions, original_size):
        """
        使用平滑融合技术将块拼接回原图
        
        输入:
            blocks: 提取的水印块列表
            block_positions: 每个块的位置信息
            original_size: 原始图像尺寸 (H, W)
        输出: 拼接后的完整水印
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
    
    def extract_watermark_from_block(self, block):
        """
        从单个块中提取水印 (多级频域特征)
        
        输入: block (B, C, 64, 64)
        输出: watermark (B, 1, 64, 64), confidence (B, 1)
        """
        b, c, h, w = block.shape

        # === 分支2: 空间域特征提取（始终启用，作为基准分支） ===
        spatial_feat = self.spatial_encoder(block)

        # === 分支1: DWT 频域特征提取（可通过 use_dwt 开关禁用） ===
        if self.use_dwt:
            coeffs_list = self.dwt(block)
            # coeffs_list: [LL_n, (LH_n, HL_n, HH_n), ..., (LH_1, HL_1, HH_1)]

            # 提取目标尺寸 (最后一级详情的大小，通常是 H/2, W/2)
            target_size = coeffs_list[-1][0].shape[-2:]

            # 将所有频域子带缩放到相同大小并拼接
            all_coeffs = []

            # LL子带
            ll_n = coeffs_list[0]
            all_coeffs.append(F.interpolate(ll_n, size=target_size, mode='bilinear', align_corners=False))

            # 详情子带
            for lh, hl, hh in coeffs_list[1:]:
                all_coeffs.append(F.interpolate(lh, size=target_size, mode='bilinear', align_corners=False))
                all_coeffs.append(F.interpolate(hl, size=target_size, mode='bilinear', align_corners=False))
                all_coeffs.append(F.interpolate(hh, size=target_size, mode='bilinear', align_corners=False))

            # 合并所有子带特征
            freq_input = torch.cat(all_coeffs, dim=1)
            freq_feat = self.freq_encoder(freq_input)

            # 上采样到原始尺寸
            freq_feat = F.interpolate(freq_feat, size=(h, w), mode='bilinear', align_corners=False)
        else:
            # 禁用 DWT 分支：用零张量填充以保持 fusion 层输入通道数不变
            freq_feat = torch.zeros((b, self.hidden_dim, h, w), device=block.device, dtype=block.dtype)

        # === 分支3: 傅里叶域特征提取（可通过 use_fft 开关禁用） ===
        if self.use_fft:
            mag, _ = self.fft(block)
            # 将幅度谱缩放到合理范围 (取 log) 以增强弱特征
            mag_log = torch.log1p(mag)
            fft_feat = self.fft_encoder(mag_log)
        else:
            # 禁用 FFT 分支：用零张量填充
            fft_feat = torch.zeros((b, self.hidden_dim, h, w), device=block.device, dtype=block.dtype)

        # === 特征融合 (DWT + Spatial + FFT) ===
        combined = torch.cat([freq_feat, spatial_feat, fft_feat], dim=1)
        fused = self.fusion(combined)
        
        # === 水印重建 ===
        extracted_watermark = self.decoder(fused)
        
        # === 置信度预测 ===
        confidence = self.confidence_head(fused)
        
        return extracted_watermark, confidence
    
    def merge_patches_to_watermark(self, tiled_watermark):
        """
        将全图尺寸的平铺水印 (H, W) 压缩回单个 watermark 图。
        采用"逆平铺"策略：对所有 block_size 区域进行平均。
        """
        b, c, h, w = tiled_watermark.shape
        size = self.block_size
        
        if h < size or w < size:
            return F.interpolate(tiled_watermark, size=(size, size), mode='bilinear', align_corners=False)
            
        patches = tiled_watermark.unfold(2, size, size).unfold(3, size, size)
        
        final_wm = patches.mean(dim=(2, 3))
        
        return final_wm

    def forward(self, watermarked_image, return_all_blocks=False):
        """
        前向传播 - 全图连续提取版本 (解决边缘突变并增强鲁棒性)
        
        输入:
            watermarked_image: 含水印图像 (B, 3, H, W)
            return_all_blocks: (已弃用，仅为兼容)
        输出:
            extracted_watermark: 提取出的 64x64 灰度水印 (B, 1, 64, 64)
            confidence: 平均置信度分数 (B, 1)
        """
        # 步骤1: 对全图进行连续解码提取
        # extract_watermark_from_block 本身是全卷积的，支持任意尺寸
        tiled_watermark, confidence = self.extract_watermark_from_block(watermarked_image)
        
        # 步骤2: 执行"逆平铺"融合，从全图中融合出最终的水印
        extracted_watermark = self.merge_patches_to_watermark(tiled_watermark)
        
        return extracted_watermark, confidence


class MultiScaleDecoder(nn.Module):
    """多尺度水印解码器"""
    
    def __init__(
        self,
        image_channels: int = 3,
        watermark_channels: int = 1,
        hidden_dim: int = 64,
        levels: int = 1,
        num_scales: int = config.num_scales,
        block_size: int = config.watermark_size,
        overlap: int = config.overlap,
        use_fft: bool = True,
        use_dwt: bool = True
    ):
        super(MultiScaleDecoder, self).__init__()

        self.num_scales = num_scales

        # 创建多个尺度的解码器
        self.decoders = nn.ModuleList([
            WatermarkDecoder(image_channels, watermark_channels, hidden_dim,
                             levels=levels, block_size=block_size, overlap=overlap,
                             use_fft=use_fft, use_dwt=use_dwt)
            for _ in range(num_scales)
        ])
        
        # 加权融合层
        self.weight_fusion = nn.Sequential(
            nn.Conv2d(watermark_channels * num_scales, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, watermark_channels, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, watermarked_image, return_all_blocks=False):
        """
        多尺度水印提取
        """
        b, c, h, w = watermarked_image.shape
        
        extracted_watermarks = []
        confidences = []
        
        for i, decoder in enumerate(self.decoders):
            # 对图像进行下采样
            scale = 2 ** i
            if scale > 1:
                scaled_image = F.interpolate(
                    watermarked_image, 
                    size=(h // scale, w // scale),
                    mode='bilinear',
                    align_corners=False
                )
            else:
                scaled_image = watermarked_image
            
            # 提取水印
            wm, conf = decoder(scaled_image)
            
            extracted_watermarks.append(wm)
            confidences.append(conf)
        
        if return_all_blocks:
            # 为了兼容性返回列表
            return extracted_watermarks, confidences
        else:
            # 加权融合
            combined = torch.cat(extracted_watermarks, dim=1)
            fused_watermark = self.weight_fusion(combined)
            
            # 平均置信度
            avg_confidence = torch.stack(confidences, dim=1).mean(dim=1)
            
            return fused_watermark, avg_confidence


def test_decoder():
    """测试解码器 (全图平铺版本)"""
    decoder = WatermarkDecoder(block_size=config.watermark_size, overlap=config.overlap)
    decoder.eval()
    
    # 测试数据
    image = torch.randn(2, 3, 256, 256)
    
    print(f"输入图像形状: {image.shape}")
    
    # 前向传播 - 推理模式
    with torch.no_grad():
        extracted_wm, confidence = decoder(image)
    
    print(f"\n推理模式:")
    print(f"提取水印形状: {extracted_wm.shape}")  # 应该是 (B, 1, 64, 64)
    print(f"平均置信度: {confidence.mean().item():.4f}")
    
    # 验证逆平铺逻辑
    tiled_wm = torch.randn(2, 1, 256, 256)
    merged_wm = decoder.merge_patches_to_watermark(tiled_wm)
    print(f"\n逆平铺验证:")
    print(f"平铺水印形状: {tiled_wm.shape}")
    print(f"融合后水印形状: {merged_wm.shape}")


if __name__ == "__main__":
    test_decoder()

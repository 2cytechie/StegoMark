import torch
import torch.nn as nn
from ..config import config
from .encoder import WatermarkEncoder
from .decoder import WatermarkDecoder, MultiScaleDecoder, SpatialTransformer
from .attack_simulator import AttackSimulator


class WatermarkNet(nn.Module):
    """完整的水印网络（编码器+攻击模拟+解码器）"""
    
    def __init__(
        self,
        image_channels: int = 3,
        watermark_channels: int = 1,
        hidden_dim: int = config.hidden_dim,
        wavelet: str = 'haar',
        levels: int = config.dwt_level,
        attack_prob: float = 0.5,
        use_multiscale_decoder: bool = True,
        num_scales: int = 3,
        block_size: int = config.watermark_size,
        overlap: int = config.overlap,
        use_stn: bool = True,
        use_fft: bool = True,
        use_dwt: bool = True,
        use_jnd: bool = True
    ):
        super(WatermarkNet, self).__init__()

        # 模块开关（消融实验用，默认 True 保持向后兼容）
        self.use_fft = use_fft
        self.use_dwt = use_dwt
        self.use_jnd = use_jnd
        self.use_stn = use_stn

        # 编码器
        self.encoder = WatermarkEncoder(
            image_channels=image_channels,
            watermark_channels=watermark_channels,
            hidden_dim=hidden_dim,
            wavelet=wavelet,
            levels=levels,
            block_size=block_size,
            overlap=overlap,
            use_fft=use_fft,
            use_dwt=use_dwt,
            use_jnd=use_jnd
        )

        # 攻击模拟器
        self.attack_simulator = AttackSimulator(prob=attack_prob)

        # STN 预处理模块
        if self.use_stn:
            self.stn = SpatialTransformer(image_channels, hidden_dim)

        # 解码器
        if use_multiscale_decoder:
            self.decoder = MultiScaleDecoder(
                image_channels=image_channels,
                watermark_channels=watermark_channels,
                hidden_dim=hidden_dim,
                levels=levels,
                num_scales=num_scales,
                block_size=block_size,
                overlap=overlap,
                use_fft=use_fft,
                use_dwt=use_dwt
            )
        else:
            self.decoder = WatermarkDecoder(
                image_channels=image_channels,
                watermark_channels=watermark_channels,
                hidden_dim=hidden_dim,
                wavelet=wavelet,
                levels=levels,
                block_size=block_size,
                overlap=overlap,
                use_fft=use_fft,
                use_dwt=use_dwt
            )

        self.use_multiscale = use_multiscale_decoder
    
    def forward(self, image, watermark, no_attack=False, combined_attack=False):
        """
        前向传播
        
        输入:
            image: 载体图像 (B, 3, H, W)
            watermark: 水印图像 (B, 1, H, W)
            no_attack: 是否跳过攻击模拟
            combined_attack: 是否应用组合攻击
        
        输出:
            watermarked_image: 含水印图像 (B, 3, H, W)
            attacked_image: 攻击后的图像 (B, 3, H, W)
            extracted_watermark: 提取的灰度水印 (B, 1, H, W)
            confidence: 置信度 (B, 1)
            theta: STN 变换矩阵
            jnd_mask: JND 掩膜 (B, 1, H, W) 用于正则化
        """
        # 编码：嵌入水印
        watermarked_image = self.encoder(image, watermark)
        
        # 获取 JND 掩膜用于正则化
        jnd_mask = self.encoder.jnd_net(image)
        
        # 攻击模拟
        if no_attack:
            attacked_image = watermarked_image
        else:
            attacked_image = self.attack_simulator(watermarked_image, combined=combined_attack)
        
        # 解码前应用 STN 纠正几何畸变
        if self.use_stn:
            rectified_image, theta = self.stn(attacked_image)
        else:
            rectified_image = attacked_image
            theta = None
        
        # 解码：提取水印
        extracted_watermark, confidence = self.decoder(rectified_image)
        
        return watermarked_image, attacked_image, extracted_watermark, confidence, theta, jnd_mask
    
    def encode(self, image, watermark):
        """仅编码（嵌入水印）"""
        return self.encoder(image, watermark)
    
    def decode(self, watermarked_image):
        """仅解码（提取水印，包含 STN 预处理）"""
        if self.use_stn:
            rectified_image, _ = self.stn(watermarked_image)
        else:
            rectified_image = watermarked_image
            
        return self.decoder(rectified_image)
    
    def get_embedding_strength(self, image=None):
        """
        获取当前嵌入强度。如果提供图像，则返回该图像的平均 JND 强度。
        """
        if image is not None:
            with torch.no_grad():
                jnd_mask = self.encoder.jnd_net(image)
                return jnd_mask.mean().item()
        return 0.5 # 默认参考值
    
    def set_embedding_strength(self, strength):
        """动态设置嵌入强度（通过修改全局配置）"""
        config.embedding_base_strength = strength


def test_watermark_net():
    """测试完整网络"""
    from ..config import config
    
    # 创建网络
    net = WatermarkNet(
        hidden_dim=64,
        attack_prob=config.attack_prob,
        use_multiscale_decoder=False,
        block_size=config.watermark_size,
        overlap=config.overlap
    )
    
    # 测试数据
    image = torch.randn(2, 3, 256, 256)  # 使用更大的图像测试分块
    watermark = torch.randn(2, 1, 64, 64)
    
    # 训练模式
    net.train()
    watermarked, attacked, extracted_wm, confidence, theta, jnd_mask = net(image, watermark)
    
    print("训练模式:")
    print(f"  输入图像: {image.shape}")
    print(f"  水印: {watermark.shape}")
    print(f"  含水印图像: {watermarked.shape}")
    print(f"  攻击后图像: {attacked.shape}")
    print(f"  提取水印: {extracted_wm.shape}")
    print(f"  置信度: {confidence.shape}")
    if theta is not None:
        print(f"  STN 变换矩阵: {theta.shape}")
    print(f"  JND 掩膜均值: {jnd_mask.mean().item():.4f}")
    print(f"  嵌入强度 (平均): {net.get_embedding_strength(image):.4f}")
    
    # 计算图像失真
    mse_image = torch.mean((image - watermarked) ** 2)
    psnr = 10 * torch.log10(1.0 / (mse_image + 1e-8))
    print(f"  PSNR: {psnr:.2f} dB")
    
    # 评估模式
    net.eval()
    with torch.no_grad():
        watermarked, attacked, extracted_wm, confidence, theta, _ = net(image, watermark, no_attack=True)
    
    print("\n评估模式 (无攻击):")
    print(f"  置信度: {confidence.mean().item():.4f}")
    
    # 测试单独编码解码
    print("\n测试单独编码解码:")
    with torch.no_grad():
        encoded = net.encode(image, watermark)
        decoded_wm, conf = net.decode(encoded)
    print(f"  编码后图像: {encoded.shape}")
    print(f"  解码水印: {decoded_wm.shape}")
    print(f"  解码置信度: {conf.mean().item():.4f}")


if __name__ == "__main__":
    test_watermark_net()

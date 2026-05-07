import os
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    """项目配置类"""
    
    # 数据路径
    data_dir: str = "data"
    train_image_dir: str = "data/train/images"
    train_watermark_dir: str = "data/train/watermarks"
    val_image_dir: str = "data/val/images"
    val_watermark_dir: str = "data/val/watermarks"
    test_image_dir: str = "data/test/images"
    test_watermark_dir: str = "data/test/watermarks"
    num_workers: int = 4  # 数据加载器线程数

    # demo参数
    demo_model_path: str = "checkpoints/best.pth"
    
    # 输出路径
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"
    save_interval: int = 10         # 检查点保存间隔
    
    # 继续训练配置
    resume_training: bool = True  # 是否开启继续训练
    resume_checkpoint: str = "checkpoints/latest.pth"  # 继续训练的检查点文件路径
    
    # 设备
    device: str = "cuda"  # 或 "cpu"

    # 图像尺寸
    image_size: int = 150
    watermark_size: int = 64
    watermark_channels: int = 1     # 水印通道数（1=灰度，3=RGB）
    overlap: int = 0            # 分块重叠区域
    
    # 训练参数
    batch_size: int = 4
    num_epochs: int = 80            # 充分训练，确保水印提取质量收敛
    learning_rate: float = 1e-4
    lr_min: float = 1e-5            # 余弦退火最低学习率
    lr_cycle_length: int = 30       # 余弦退火周期长度
    weight_decay: float = 1e-5
    hidden_dim: int = 128           # 隐藏层维度
    num_scales: int = 3             # 多尺度训练层数
    use_multiscale_decoder: bool = True  # 是否使用多尺度解码器
    
    # 嵌入强度控制（核心参数：控制水印嵌入对原始图像的修改幅度）
    embedding_base_strength: float = 0.08  # 基础嵌入强度，平衡画质与鲁棒性
    # 渐进式嵌入强度安排 (epoch: strength)
    # 前半段低强度保画质，后半段逐步提升鲁棒性
    embedding_strength_schedule: dict = None
                                           # 推荐范围: [0.05, 0.15]
    
    # DFT参数
    dft_radius_min: float = 0.1     # DFT 嵌入半径最小值 (归一化 0-1)
    dft_radius_max: float = 0.5     # DFT 嵌入半径最大值 (归一化 0-1)
    
    # 损失权重
    lambda_image: float = 1.0       # 图像失真损失权重 (适度控制画质)
    lambda_watermark: float = 1.5   # 水印提取损失权重 (加大以提升水印质量)
    lambda_sync: float = 0.5        # 同步损失权重 (提升攻击鲁棒性)
    lambda_confidence: float = 0.3  # 置信度损失权重 (帮助解码器检测水印)
    lambda_perceptual: float = 0.8  # 感知损失权重 (大幅提升SSIM)
    lambda_stn: float = 0.01        # STN 对齐损失权重
    lambda_ecc: float = 0.2         # ECC 引导损失权重
    
    # DWT参数
    dwt_wavelet: str = "haar"       # 小波基
    dwt_level: int = 1              # 分解层数
    
    # 攻击模拟参数
    attack_prob: float = 0.4        # 攻击概率 (适度增加攻击提升鲁棒性)
    
    # 评估指标阈值
    psnr_threshold: float = 35.0
    nc_threshold: float = 0.9
    ber_threshold: float = 0.1
    ssim_threshold: float = 0.9
    
    def __post_init__(self):
        """确保目录存在 + 初始化默认强度计划"""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        if self.embedding_strength_schedule is None:
            self.embedding_strength_schedule = {
                0: 0.04,
                15: 0.06,
                30: 0.08,
                50: 0.10,
                65: 0.12
            }


# 全局配置实例
config = Config()
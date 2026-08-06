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
    demo_model_path: str = "checkpoints/full/best.pth"
    
    # 输出路径
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"
    log_dir: str = "log"            # 日志输出目录
    save_interval: int = 10         # 检查点保存间隔
    
    # 继续训练配置
    resume_training: bool = False  # 是否继续训练
    resume_checkpoint: str = "checkpoints/latest.pth"
    
    # 设备
    device: str = "cuda"  # 或 "cpu"

    # 图像尺寸
    image_size: int = 140             # 4×64，训练/推理尺寸一致
    watermark_size: int = 32
    watermark_channels: int = 1     # 水印通道数（1=灰度，3=RGB）
    overlap: int = 0            # 分块重叠区域
    
    # 训练参数
    batch_size: int = 32
    num_epochs: int = 110
    learning_rate: float = 4e-4      # 开方缩放：1e-4 * sqrt(32/2) = 4e-4
    lr_min: float = 4e-5            # 余弦退火最低学习率（同步缩放）
    lr_cycle_length: int = 100      # 100 epoch 一次温柔重启（补偿大batch下更新步数减少）
    weight_decay: float = 1e-5
    hidden_dim: int = 128           # 隐藏层维度
    num_scales: int = 3             # 多尺度训练层数
    use_multiscale_decoder: bool = True  # 是否使用多尺度解码器
    
    # 嵌入强度控制（核心参数）
    embedding_base_strength: float = 0.3  # 最终目标强度
    # 渐进式嵌入强度安排 (epoch: strength)
    embedding_strength_schedule: dict = None
    
    # JND 网络正则化参数（启用，限制 JND 在平滑区域过度激活以保护结构）
    lambda_jnd: float = 0.5
    jnd_target_mean: float = 0.3

    # DFT参数
    dft_radius_min: float = 0.1     # DFT 嵌入半径最小值 (归一化 0-1)
    dft_radius_max: float = 0.5     # DFT 嵌入半径最大值 (归一化 0-1)

    # 损失权重
    lambda_image: float = 1.0       # 图像失真损失（降低权重，避免 PSNR 虚高、水印信号过弱）
    lambda_watermark: float = 2.0   # 水印提取损失（提升权重，强化水印学习）
    lambda_sync: float = 0.5        # 同步损失
    lambda_confidence: float = 0.3  # 置信度损失
    lambda_perceptual: float = 0.1  # 感知损失（启用，直接约束 VGG 特征结构）
    lambda_stn: float = 0.01        # STN 对齐损失
    lambda_ecc: float = 0.2         # ECC 引导损失
    lambda_ssim: float = 0.5        # SSIM 损失（直接优化结构相似性，弥补 MSE 不感知结构的问题）
    use_perceptual: bool = True     # 启用感知损失（VGG 结构约束）
    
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
        os.makedirs(self.log_dir, exist_ok=True)
        if self.embedding_strength_schedule is None:
            # 渐进式嵌入强度 schedule —— 让强度从 0.08 平滑增长到 0.3 目标值
            # 修复原 schedule 上限过低（0.06）导致水印信号弱、BER 偏高的问题
            self.embedding_strength_schedule = {
                0:   0.08,   # 起步强度（比原 0.04 翻倍，立即改善 BER）
                20:  0.15,   # 中等强度，加速水印学习
                50:  0.25,   # 接近目标强度
                80:  0.30,   # 达到 embedding_base_strength 目标
            }


# 全局配置实例
config = Config()
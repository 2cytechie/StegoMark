#!/usr/bin/env python3
"""
StegoMark 盲水印系统演示脚本

这个脚本演示了如何使用 StegoMark 进行水印嵌入和提取。
"""

import os
import sys
import torch
import torch.nn.functional as F
import argparse
from PIL import Image
import torchvision.transforms as transforms
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import WatermarkNet
from src.extract import WatermarkExtractor
from src.utils.visualizer import save_comparison
from src.utils.metrics import evaluate_watermark_system, calculate_psnr, calculate_nc
from src.utils.logger import setup_logging
from src.config import config
from src.data import WatermarkDataset


def pad_to_multiple(tensor, multiple=64, mode='reflect'):
    """
    将图像张量填充到指定倍数的尺寸
    
    输入:
        tensor: (B, C, H, W)
        multiple: 填充到的倍数
        mode: 填充模式 ('reflect', 'replicate', 'constant')
    返回:
        padded: 填充后的张量
        original_size: 原始尺寸 (H, W)
    """
    b, c, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)
    
    # 填充: (左, 右, 上, 下)
    padding = (0, pad_w, 0, pad_h)
    padded = F.pad(tensor, padding, mode=mode)
    
    return padded, (h, w)


def crop_to_original(tensor, original_size):
    """
    将填充后的张量裁剪回原始尺寸

    输入:
        tensor: (B, C, H_padded, W_padded)
        original_size: (H, W)
    返回:
        cropped: (B, C, H, W)
    """
    h, w = original_size
    return tensor[:, :, :h, :w]


def stretch_attack(x, mode='vertical', scale_range=(0.8, 1.2)):
    """
    拉伸攻击：对图像进行非等比缩放后还原到原始尺寸，模拟纵横比失真。

    输入:
        x: (B, C, H, W)
        mode: 'vertical'=垂直拉伸(改变高度), 'horizontal'=水平拉伸(改变宽度)
        scale_range: 拉伸比例随机采样范围
    返回:
        还原到原始 (H, W) 的攻击后图像
    """
    b, c, h, w = x.shape
    scale = random.uniform(*scale_range)
    if mode == 'vertical':
        new_h = max(1, int(h * scale))
        stretched = F.interpolate(x, size=(new_h, w), mode='bilinear', align_corners=False)
    else:
        new_w = max(1, int(w * scale))
        stretched = F.interpolate(x, size=(h, new_w), mode='bilinear', align_corners=False)
    # 还原到原始尺寸，使解码器 unfold 仍能完整覆盖
    restored = F.interpolate(stretched, size=(h, w), mode='bilinear', align_corners=False)
    return torch.clamp(restored, 0, 1)


def demo_embed_extract(dataset, checkpoint_path=None):
    """演示水印嵌入和提取"""
    print("=" * 60)
    print("StegoMark 盲水印系统演示")
    print("=" * 60)

    # 更加鲁棒的设备检测，防止 CUDA 环境损坏导致的崩溃
    device = torch.device('cpu') # 默认 CPU
    if config.device == 'cuda' and torch.cuda.is_available():
        import subprocess
        test_code = "import torch; torch.zeros(1).cuda(); torch.fft.fft(torch.zeros(1).cuda())"
        try:
            # 在子进程中运行测试代码，超时时间 5 秒
            subprocess.run([sys.executable, "-c", test_code], check=True, capture_output=True, timeout=5)
            device = torch.device('cuda')
        except Exception as e:
            print(f"\n警告: CUDA 环境不可用 ({e})，自动回退到 CPU")
            device = torch.device('cpu')
        
    print(f"\n使用设备: {device}")

    # 创建或加载模型
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"加载模型: {checkpoint_path}")
        extractor = WatermarkExtractor(checkpoint_path, device=str(device))
        model = extractor.model
        if extractor.checkpoint_epoch > 0:
            print(f"模型训练次数: {extractor.checkpoint_epoch} epochs")
    else:
        print(f"警告: 未找到模型文件 {checkpoint_path}，创建新模型（未训练）")
        model = WatermarkNet(
            image_channels=3,
            watermark_channels=1,
            hidden_dim=config.hidden_dim,
            block_size=config.watermark_size,
            overlap=config.overlap
        ).to(device)
    
    model.eval()
    
    # 从 Dataset 获取一个样本数据
    idx = random.randint(0, len(dataset) - 1)
    images, watermarks = dataset[idx]
    
    image_tensor = images.unsqueeze(0).to(device)
    watermark_tensor = watermarks.unsqueeze(0).to(device)
    
    print(f"\n图像尺寸: {image_tensor.shape}")
    print(f"水印尺寸: {watermark_tensor.shape}")
    
    # 将图像填充到64的倍数（确保解码器unfold能覆盖所有像素）
    image_padded, original_size = pad_to_multiple(image_tensor, multiple=64)
    if original_size != (image_padded.shape[2], image_padded.shape[3]):
        print(f"    - 图像尺寸不是64的倍数，从 {original_size} 填充到 ({image_padded.shape[2]}, {image_padded.shape[3]})")
    
    # 嵌入水印 - 编码器内部进行分块处理
    print("\n[1] 嵌入水印...")
    print(f"    - 将图像分块 {config.watermark_size}x{config.watermark_size} 处理")
    print("    - 在每个块中进行DWT分解和水印嵌入")
    with torch.no_grad():
        watermarked_padded = model.encode(image_padded, watermark_tensor)
    
    # 将含水印图像裁剪回原始尺寸（用于显示和保存）
    watermarked = crop_to_original(watermarked_padded, original_size)
    
    # 提取水印（使用填充后的完整图像，确保所有像素都被unfold覆盖）
    print("[2] 提取水印...")
    with torch.no_grad():
        extracted_wm, confidence = model.decode(watermarked_padded)
    
    print(f"    - 提取水印尺寸: {extracted_wm.shape}")
    print(f"    - 置信度: {confidence.item():.4f}")
    
    # 调整原始水印尺寸以匹配提取的水印尺寸（用于计算NC和BER）
    import torch.nn.functional as F
    watermark_tensor_resized = F.interpolate(
        watermark_tensor, 
        size=(extracted_wm.shape[2], extracted_wm.shape[3]),
        mode='bilinear',
        align_corners=False
    )
    
    # 计算指标（使用裁剪回原始尺寸的含水印图像进行PSNR/SSIM评估）
    print("[3] 计算评估指标...")
    metrics = evaluate_watermark_system(
        image_tensor, watermarked, watermark_tensor_resized, extracted_wm
    )
    
    print("\n" + "=" * 60)
    print("评估结果:")
    print("=" * 60)
    print(f"  PSNR (图像质量): {metrics['psnr']:.2f} dB")
    print(f"  SSIM (结构相似): {metrics['ssim']:.4f}")
    print(f"  NC   (水印相关): {metrics['nc']:.4f}")
    if 'wm_ssim' in metrics:
        print(f"  SSIM (水印结构): {metrics['wm_ssim']:.4f}")
    print(f"  BER  (误码率):   {metrics['ber']:.4f}")
    print(f"  置信度:          {confidence.item():.4f}")
    print("=" * 60)
    
    # 保存结果到 outputs 文件夹
    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存对比图
    comparison_path = os.path.join(output_dir, 'comparison.png')
    save_comparison(
        original_image=image_tensor, watermarked_image=watermarked,
        original_watermark=watermark_tensor, extracted_watermark=extracted_wm,
        save_path=comparison_path, metrics=metrics,
        confidence=confidence.item()
    )
    
    # 保存单独的图片
    def save_tensor(tensor, path, mode='RGB'):
        img = tensor.squeeze(0).cpu()
        if mode == 'L' and img.dim() == 3 and img.shape[0] == 1:
            # 单通道灰度图
            img = transforms.ToPILImage()(img)
        else:
            img = transforms.ToPILImage()(img)
        img.save(path)
    
    save_tensor(watermarked, os.path.join(output_dir, 'watermarked.png'), mode='RGB')
    save_tensor(extracted_wm, os.path.join(output_dir, 'extracted_watermark.png'), mode='L')
    
    print(f"\n结果已保存到 {output_dir}/ 目录")
    print(f"  - comparison.png: 对比图")
    print(f"  - watermarked.png: 含水印图像")
    print(f"  - extracted_watermark.png: 提取的水印")
    
    return metrics


def demo_robustness(data_loader, checkpoint_path=None):
    """演示鲁棒性测试"""
    print("\n" + "=" * 60)
    print("鲁棒性测试演示")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建或加载模型
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"加载模型: {checkpoint_path}")
        extractor = WatermarkExtractor(checkpoint_path, device=str(device))
        model = extractor.model
        if extractor.checkpoint_epoch > 0:
            print(f"模型训练次数: {extractor.checkpoint_epoch} epochs")
    else:
        print(f"警告: 未找到模型文件 {checkpoint_path}，创建新模型（未训练）")
        model = WatermarkNet(
            image_channels=3,
            watermark_channels=1,
            hidden_dim=config.hidden_dim,
            block_size=config.watermark_size,
            overlap=config.overlap
        ).to(device)
    
    model.eval()
    
    # 从 Dataset 获取一个样本数据
    idx = random.randint(0, len(data_loader) - 1)
    images, watermarks = data_loader[idx]
    
    # 添加 batch 维度
    image_tensor = images.unsqueeze(0).to(device)
    watermark_tensor = watermarks.unsqueeze(0).to(device)
    
    print(f"\n图像尺寸: {image_tensor.shape}")
    print(f"水印尺寸: {watermark_tensor.shape}")
    
    # 将图像填充到64的倍数
    image_padded, original_size = pad_to_multiple(image_tensor, multiple=64)
    if original_size != (image_padded.shape[2], image_padded.shape[3]):
        print(f"    - 图像尺寸不是64的倍数，从 {original_size} 填充到 ({image_padded.shape[2]}, {image_padded.shape[3]})")
    
    # 嵌入水印
    print("\n嵌入水印...")
    with torch.no_grad():
        watermarked_padded = model.encode(image_padded, watermark_tensor)
    
    # 裁剪回原始尺寸（用于PSNR评估和显示）
    watermarked = crop_to_original(watermarked_padded, original_size)
    
    # 测试各种攻击
    from src.models import AttackSimulator
    attack_sim = AttackSimulator(prob=1.0).to(device)
    attack_sim.eval()
    
    attacks = {
        '无攻击': lambda x: x,
        '高斯模糊': attack_sim.gaussian_blur,
        '高斯噪声': attack_sim.gaussian_noise,
        'JPEG压缩': attack_sim.jpeg_compression,
        '随机裁剪': attack_sim.random_crop_resize,
        '旋转': attack_sim.random_rotate,
        '垂直拉伸': lambda x: stretch_attack(x, mode='vertical'),
        '水平拉伸': lambda x: stretch_attack(x, mode='horizontal'),
    }
    
    print("\n攻击类型          PSNR(dB)    NC        WM-SSIM")
    print("-" * 50)
    
    # 先提取一次水印以获取尺寸（使用填充后的完整图像）
    with torch.no_grad():
        sample_extracted, _ = model.decode(watermarked_padded)
    
    # 调整原始水印尺寸以匹配提取的水印尺寸
    watermark_tensor_resized = F.interpolate(
        watermark_tensor,
        size=(sample_extracted.shape[2], sample_extracted.shape[3]),
        mode='bilinear',
        align_corners=False
    )
    
    # 准备保存攻击结果对比图
    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    results = []
    for name, attack_fn in attacks.items():
        # 对填充后的含水印图像应用攻击
        attacked_padded = attack_fn(watermarked_padded)
        # 裁剪回原始尺寸（用于PSNR评估）
        attacked = crop_to_original(attacked_padded, original_size)
        
        # 提取水印（使用填充后的攻击图像，确保解码完整覆盖）
        with torch.no_grad():
            extracted, _ = model.decode(attacked_padded)
        
        # 计算指标
        from src.utils.metrics import calculate_ssim
        psnr = calculate_psnr(image_tensor, attacked)
        nc = calculate_nc(watermark_tensor_resized, extracted)
        wm_ssim = calculate_ssim(watermark_tensor_resized, extracted)
        
        # 计算BER
        from src.utils.metrics import calculate_ber
        ber = calculate_ber(watermark_tensor_resized, extracted)
        
        print(f"{name:<12} {psnr:>8.2f}  {nc:>8.4f}  {wm_ssim:>8.4f}")
        results.append((name, psnr, nc, wm_ssim))
        
        # 保存该攻击的对比图
        attack_metrics = {
            'psnr': psnr,
            'ssim': 0,  # 暂不计算载体SSIM
            'nc': nc,
            'ber': ber,
            'wm_ssim': wm_ssim
        }
        
        # 将中文攻击名称转换为英文文件名
        attack_name_map = {
            '无攻击': 'no_attack',
            '高斯模糊': 'gaussian_blur',
            '高斯噪声': 'gaussian_noise',
            'JPEG压缩': 'jpeg_compression',
            '随机裁剪': 'random_crop',
            '旋转': 'rotation',
            '垂直拉伸': 'vertical_stretch',
            '水平拉伸': 'horizontal_stretch'
        }
        filename = attack_name_map.get(name, name)
        comparison_path = os.path.join(output_dir, f'robustness_{filename}.png')
        
        save_comparison(
            image_tensor, attacked,
            watermark_tensor_resized, extracted,
            comparison_path, attack_metrics
        )
    
    print("-" * 50)
    print(f"\n攻击对比图已保存到 {output_dir}/ 目录:")
    for name in attacks.keys():
        filename = attack_name_map.get(name, name)
        print(f"  - robustness_{filename}.png: {name}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='StegoMark 演示')
    parser.add_argument('--checkpoint', type=str, default=config.demo_model_path, help='模型检查点路径')
    parser.add_argument('--mode', type=str, default='all',
                        choices=['embed', 'robustness', 'all'],
                        help='演示模式: embed=嵌入提取, robustness=鲁棒性测试, all=全部')
    parser.add_argument('--log_dir', type=str, default=config.log_dir, help='日志输出目录')
    parser.add_argument('--no_log', action='store_true', help='禁用日志文件记录')
    args = parser.parse_args()

    # 启用日志记录（写入 log 目录，文件名带时间戳）
    if not args.no_log:
        log_path = setup_logging('demo', log_dir=args.log_dir)
        print(f"[日志] 演示日志将保存到: {log_path}")
        print('-' * 60)

    test_dataset = WatermarkDataset(
        image_dir=config.test_image_dir,
        watermark_dir=config.test_watermark_dir,
        image_size=None,
        watermark_size=config.watermark_size,
        enable_augmentation=False
    )

    if args.mode in ['embed', 'all']:
        demo_embed_extract(test_dataset, args.checkpoint)
    
    if args.mode in ['robustness', 'all']:
        demo_robustness(test_dataset, args.checkpoint)
    
    print("\n演示完成！")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
StegoMark 消融实验脚本

对比完整模型与 5 种消融变体（不含 FFT / DWT / JND / STN / 多尺度解码器）
在 6 种攻击（无攻击、高斯模糊、高斯噪声、JPEG 压缩、随机裁剪、旋转）下的 NC 值。

使用前请先用以下命令训练各变体模型：
    python src/train.py --ablation full
    python src/train.py --ablation no_fft
    python src/train.py --ablation no_dwt
    python src/train.py --ablation no_jnd
    python src/train.py --ablation no_stn
    python src/train.py --ablation no_multiscale

然后运行：
    python ablation_study.py --num_samples 5
"""

import os
import sys
import argparse
import random
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import config
from src.data import WatermarkDataset
from src.models import WatermarkNet
from src.utils.metrics import calculate_nc, calculate_psnr, calculate_ssim, calculate_ber, evaluate_watermark_system
from src.utils.visualizer import save_comparison
from src.utils.logger import setup_logging
from src.models.attack_simulator import AttackSimulator
import torchvision.transforms as transforms

# 复用 demo.py 的填充工具
from demo import pad_to_multiple, crop_to_original


# 变体定义：(显示名称, 子目录名, 模型构造开关字典)
VARIANTS = [
    ("完整模型",         "full",           dict(use_fft=True,  use_dwt=True,  use_jnd=True,  use_stn=True,  use_multiscale_decoder=True)),
    ("不含FFT",          "no_fft",         dict(use_fft=False, use_dwt=True,  use_jnd=True,  use_stn=True,  use_multiscale_decoder=True)),
    ("不含DWT",          "no_dwt",         dict(use_fft=True,  use_dwt=False, use_jnd=True,  use_stn=True,  use_multiscale_decoder=True)),
    ("不含JND",          "no_jnd",         dict(use_fft=True,  use_dwt=True,  use_jnd=False, use_stn=True,  use_multiscale_decoder=True)),
    ("不含STN",          "no_stn",         dict(use_fft=True,  use_dwt=True,  use_jnd=True,  use_stn=False, use_multiscale_decoder=True)),
    ("不含多尺度解码器", "no_multiscale",  dict(use_fft=True,  use_dwt=True,  use_jnd=True,  use_stn=True,  use_multiscale_decoder=False)),
]

# 攻击类型列表（顺序即表格列顺序）
ATTACKS = ['无攻击', '高斯模糊', '高斯噪声', 'JPEG压缩', '随机裁剪', '旋转']

# 攻击中文名 -> 英文文件名（与 demo.py 鲁棒性测试命名规范一致）
ATTACK_NAME_MAP = {
    '无攻击': 'no_attack',
    '高斯模糊': 'gaussian_blur',
    '高斯噪声': 'gaussian_noise',
    'JPEG压缩': 'jpeg_compression',
    '随机裁剪': 'random_crop',
    '旋转': 'rotation'
}


def save_tensor(tensor, path, mode='RGB'):
    """将张量保存为图片（实现与 demo.py 的 save_tensor 完全一致）"""
    img = tensor.squeeze(0).cpu()
    if mode == 'L' and img.dim() == 3 and img.shape[0] == 1:
        # 单通道灰度图
        img = transforms.ToPILImage()(img)
    else:
        img = transforms.ToPILImage()(img)
    img.save(path)


def resolve_device():
    """与 demo.py 一致的健壮设备检测"""
    device = torch.device('cpu')
    if config.device == 'cuda' and torch.cuda.is_available():
        import subprocess
        test_code = "import torch; torch.zeros(1).cuda(); torch.fft.fft(torch.zeros(1).cuda())"
        try:
            subprocess.run([sys.executable, "-c", test_code], check=True, capture_output=True, timeout=5)
            device = torch.device('cuda')
        except Exception as e:
            print(f"警告: CUDA 环境不可用 ({e})，自动回退到 CPU")
            device = torch.device('cpu')
    return device


def load_variant_model(ckpt_path, variant_kwargs, device):
    """加载变体模型（使用 strict=False 容错，适配禁用模块后的检查点）"""
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = checkpoint.get('args', None)
    hidden_dim = getattr(args, 'hidden_dim', config.hidden_dim) if args else config.hidden_dim

    model = WatermarkNet(hidden_dim=hidden_dim, attack_prob=0.0, **variant_kwargs).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    return model


def evaluate_variant(model, dataset, device, num_samples=5, variant_dir=None, save_images=True):
    """对单个变体模型在 6 种攻击下计算平均 NC，并保存代表性样本的提取水印图片。

    图片保存方式与 demo.py 一致：
      - variant_dir/watermarked.png            含水印图像（无攻击）
      - variant_dir/extracted_watermark.png     无攻击下提取的水印
      - variant_dir/comparison.png             无攻击对比图
      - variant_dir/extracted_{attack}.png     各攻击下提取的水印
      - variant_dir/robustness_{attack}.png    各攻击对比图
    仅对首个采样保存图片（与 demo.py 单样本可视化一致），NC 仍对所有采样取平均。
    """
    attack_sim = AttackSimulator(prob=1.0).to(device)
    attack_sim.eval()
    attack_fns = {
        '无攻击':   lambda x: x,
        '高斯模糊': attack_sim.gaussian_blur,
        '高斯噪声': attack_sim.gaussian_noise,
        'JPEG压缩': attack_sim.jpeg_compression,
        '随机裁剪': attack_sim.random_crop_resize,
        '旋转':     attack_sim.random_rotate,
    }

    nc_results = {name: [] for name in ATTACKS}

    # 限制采样数不超过数据集大小
    actual_samples = min(num_samples, len(dataset))

    # 是否保存代表性样本图片
    do_save = save_images and variant_dir is not None
    if do_save:
        os.makedirs(variant_dir, exist_ok=True)

    for sample_idx in range(actual_samples):
        idx = random.randint(0, len(dataset) - 1)
        image, watermark = dataset[idx]
        image_tensor = image.unsqueeze(0).to(device)
        watermark_tensor = watermark.unsqueeze(0).to(device)

        # 填充到 64 的倍数，确保解码器 unfold 覆盖所有像素
        image_padded, original_size = pad_to_multiple(image_tensor, multiple=64)

        with torch.no_grad():
            watermarked_padded = model.encode(image_padded, watermark_tensor)

        # 裁剪回原始尺寸（用于显示与 PSNR 评估），与 demo.py 一致
        watermarked = crop_to_original(watermarked_padded, original_size)

        # 先提取一次水印以获取尺寸（无攻击），与 demo.py 一致
        with torch.no_grad():
            sample_extracted, _ = model.decode(watermarked_padded)

        # 调整原始水印尺寸以匹配提取的水印尺寸
        wm_resized = F.interpolate(
            watermark_tensor,
            size=(sample_extracted.shape[2], sample_extracted.shape[3]),
            mode='bilinear',
            align_corners=False
        )

        # 仅对首个采样保存图片（与 demo.py 单样本演示一致）
        is_first = (sample_idx == 0)
        if do_save and is_first:
            # 含水印图像 + 无攻击提取水印（与 demo.py 嵌入提取演示一致）
            save_tensor(watermarked, os.path.join(variant_dir, 'watermarked.png'), mode='RGB')
            save_tensor(sample_extracted, os.path.join(variant_dir, 'extracted_watermark.png'), mode='L')

            # 无攻击对比图
            no_atk_metrics = evaluate_watermark_system(
                image_tensor, watermarked, wm_resized, sample_extracted
            )
            save_comparison(
                original_image=image_tensor, watermarked_image=watermarked,
                original_watermark=wm_resized, extracted_watermark=sample_extracted,
                save_path=os.path.join(variant_dir, 'comparison.png'),
                metrics=no_atk_metrics
            )

        for attack_name, attack_fn in attack_fns.items():
            with torch.no_grad():
                attacked_padded = attack_fn(watermarked_padded)
                extracted_wm, _ = model.decode(attacked_padded)

            nc = calculate_nc(wm_resized, extracted_wm)
            nc_results[attack_name].append(nc)

            # 首个采样：保存各攻击下的提取水印与对比图（与 demo.py 鲁棒性演示一致）
            if do_save and is_first:
                attacked = crop_to_original(attacked_padded, original_size)
                psnr = calculate_psnr(image_tensor, attacked)
                wm_ssim = calculate_ssim(wm_resized, extracted_wm)
                ber = calculate_ber(wm_resized, extracted_wm)
                atk_metrics = {
                    'psnr': psnr,
                    'ssim': 0,  # 暂不计算载体SSIM，与 demo.py 一致
                    'nc': nc,
                    'ber': ber,
                    'wm_ssim': wm_ssim
                }
                filename = ATTACK_NAME_MAP.get(attack_name, attack_name)
                # 提取的水印图片（单独保存，便于查看）
                save_tensor(extracted_wm, os.path.join(variant_dir, f'extracted_{filename}.png'), mode='L')
                # 对比图（与 demo.py 鲁棒性测试命名一致）
                save_comparison(
                    image_tensor, attacked,
                    wm_resized, extracted_wm,
                    os.path.join(variant_dir, f'robustness_{filename}.png'),
                    atk_metrics
                )

    return {name: (sum(vals) / len(vals) if vals else 0.0) for name, vals in nc_results.items()}


def plot_results(results, output_path):
    """生成分组柱状图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    # 中文字体处理（Windows 11 优先使用系统字体）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 仅绘制有结果的变体，保持 VARIANTS 顺序
    active = [(name, subdir) for (name, subdir, _) in VARIANTS if subdir in results]
    variant_names = [name for name, _ in active]
    subdirs = [sub for _, sub in active]
    n_variants = len(active)
    n_attacks = len(ATTACKS)

    x = np.arange(n_attacks)
    width = 0.8 / max(n_variants, 1)

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, subdir in enumerate(subdirs):
        values = [results[subdir][atk] for atk in ATTACKS]
        ax.bar(x + i * width, values, width, label=variant_names[i])

    ax.set_ylabel('NC 值')
    ax.set_title('StegoMark 消融实验：各变体在不同攻击下的 NC 值')
    ax.set_xticks(x + width * (n_variants - 1) / 2)
    ax.set_xticklabels(ATTACKS)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='StegoMark 消融实验')
    parser.add_argument('--checkpoint_dir', type=str, default=config.checkpoint_dir,
                        help='检查点根目录，各变体在子目录中（默认 checkpoints/）')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='每个变体每个攻击的采样图像数（默认 5）')
    parser.add_argument('--device', type=str, default=config.device,
                        help='设备：cuda 或 cpu')
    parser.add_argument('--output_dir', type=str,
                        default=os.path.join(config.output_dir, 'ablation'),
                        help='输出目录（默认 outputs/ablation/）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子，保证可复现')
    parser.add_argument('--log_dir', type=str, default=config.log_dir, help='日志输出目录')
    parser.add_argument('--no_log', action='store_true', help='禁用日志文件记录')
    parser.add_argument('--no_save_images', action='store_true', help='禁用提取水印图片的保存')
    args = parser.parse_args()

    # 启用日志记录（写入 log 目录，文件名带时间戳）
    if not args.no_log:
        log_path = setup_logging('ablation', log_dir=args.log_dir)
        print(f"[日志] 消融实验日志将保存到: {log_path}")
        print('-' * 60)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device()
    print(f"使用设备: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载测试数据集
    dataset = WatermarkDataset(
        image_dir=config.test_image_dir,
        watermark_dir=config.test_watermark_dir,
        image_size=None,
        watermark_size=config.watermark_size,
        enable_augmentation=False
    )
    print(f"测试集大小: {len(dataset)}")

    # 逐个评估变体
    results = {}  # subdir -> {攻击名: 平均NC}
    for display_name, subdir, kwargs in VARIANTS:
        ckpt_path = os.path.join(args.checkpoint_dir, subdir, 'best.pth')
        if not os.path.exists(ckpt_path):
            print(f"[跳过] 未找到变体 '{display_name}' 的检查点: {ckpt_path}")
            continue
        print(f"\n[评估] {display_name} (检查点: {ckpt_path})")
        # 每个变体的图片输出目录（按关闭的模块命名）
        variant_dir = os.path.join(args.output_dir, subdir)
        model = load_variant_model(ckpt_path, kwargs, device)
        nc_results = evaluate_variant(
            model, dataset, device, args.num_samples,
            variant_dir=variant_dir,
            save_images=not args.no_save_images
        )
        results[subdir] = nc_results
        for atk, nc in nc_results.items():
            print(f"  {atk}: {nc:.4f}")
        if not args.no_save_images:
            print(f"  提取水印图片已保存到: {variant_dir}/")
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not results:
        print("\n错误: 未找到任何变体检查点。")
        print("请先用以下命令训练各变体模型：")
        for _, subdir, _ in VARIANTS:
            print(f"  python src/train.py --ablation {subdir}")
        return

    # 打印汇总表格
    print("\n" + "=" * 90)
    print("消融实验汇总（NC 值）")
    print("=" * 90)
    header = f"{'变体':<18}" + "".join(f"{atk:>12}" for atk in ATTACKS)
    print(header)
    print("-" * 90)
    for display_name, subdir, _ in VARIANTS:
        if subdir not in results:
            continue
        row = f"{display_name:<18}"
        for atk in ATTACKS:
            row += f"{results[subdir][atk]:>12.4f}"
        print(row)
    print("=" * 90)

    # 保存 CSV
    csv_path = os.path.join(args.output_dir, 'ablation_results.csv')
    with open(csv_path, 'w', encoding='utf-8-sig') as f:
        f.write("变体," + ",".join(ATTACKS) + "\n")
        for display_name, subdir, _ in VARIANTS:
            if subdir not in results:
                continue
            f.write(display_name + ",")
            f.write(",".join(f"{results[subdir][atk]:.4f}" for atk in ATTACKS))
            f.write("\n")
    print(f"\nCSV 已保存: {csv_path}")

    # 生成对比柱状图
    plot_path = os.path.join(args.output_dir, 'ablation_nc_comparison.png')
    plot_results(results, plot_path)
    print(f"对比图已保存: {plot_path}")


if __name__ == '__main__':
    main()

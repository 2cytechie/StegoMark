import os
import sys
import torch
import argparse
from PIL import Image
import torchvision.transforms as transforms
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import WatermarkNet
from src.utils import calculate_psnr, calculate_ssim, calculate_nc, calculate_ber, ImageRepairer, setup_logging
from src.data.transforms import ResizeAndTile, ResizeMultipleOf
from src.config import config


class WatermarkExtractor:
    """水印提取器"""
    
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device)
        self.checkpoint_epoch = -1
        self.checkpoint_args = None
        
        # 加载模型
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        print(f"模型加载完成，设备: {self.device}")
    
    def _load_model(self, checkpoint_path):
        """加载模型（严格模式，确保所有权重匹配）"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        args = checkpoint.get('args', None)
        self.checkpoint_epoch = checkpoint.get('epoch', -1) + 1  # 保存训练次数
        self.checkpoint_args = args
        
        # 恢复训练时的嵌入强度
        saved_strength = checkpoint.get('embedding_strength', None)
        if saved_strength is not None:
            config.embedding_base_strength = saved_strength
            print(f"恢复嵌入强度: {saved_strength:.4f}")
        
        # 创建模型，确保结构与训练时完全一致
        if args:
            print(f"从检查点恢复模型配置:")
            print(f"  - hidden_dim: {args.hidden_dim}")
            print(f"  - use_multiscale_decoder: {getattr(args, 'use_multiscale', False)}")
            print(f"  - num_scales: {getattr(args, 'num_scales', 3)}")
            print(f"  - use_fft: {getattr(args, 'use_fft', True)}")
            print(f"  - use_dwt: {getattr(args, 'use_dwt', True)}")
            print(f"  - use_jnd: {getattr(args, 'use_jnd', True)}")
            print(f"  - use_stn: {getattr(args, 'use_stn', True)}")
            model = WatermarkNet(
                hidden_dim=args.hidden_dim,
                attack_prob=0.0,
                use_multiscale_decoder=getattr(args, 'use_multiscale', False),
                num_scales=getattr(args, 'num_scales', 3),
                use_fft=getattr(args, 'use_fft', True),
                use_dwt=getattr(args, 'use_dwt', True),
                use_jnd=getattr(args, 'use_jnd', True),
                use_stn=getattr(args, 'use_stn', True),
            )
        else:
            print("警告: 检查点中无 args 信息，使用默认配置创建模型")
            model = WatermarkNet()
        
        # 检查键匹配情况
        model_dict = model.state_dict()
        ckpt_dict = checkpoint['model_state_dict']
        
        missing_keys = set(model_dict.keys()) - set(ckpt_dict.keys())
        unexpected_keys = set(ckpt_dict.keys()) - set(model_dict.keys())
        shape_mismatch_keys = []
        
        common_keys = set(model_dict.keys()) & set(ckpt_dict.keys())
        for key in common_keys:
            if model_dict[key].shape != ckpt_dict[key].shape:
                shape_mismatch_keys.append(key)
        
        if missing_keys:
            print(f"警告: 模型中缺少 {len(missing_keys)} 个键")
            for k in sorted(list(missing_keys))[:10]:
                print(f"  - {k}")
        
        if unexpected_keys:
            print(f"警告: 检查点中有 {len(unexpected_keys)} 个额外键")
            for k in sorted(list(unexpected_keys))[:10]:
                print(f"  - {k}")
        
        if shape_mismatch_keys:
            print(f"警告: {len(shape_mismatch_keys)} 个键形状不匹配")
            for k in shape_mismatch_keys:
                print(f"  - {k}: 模型 {model_dict[k].shape} vs 检查点 {ckpt_dict[k].shape}")
        
        if missing_keys or unexpected_keys or shape_mismatch_keys:
            print("尝试使用 strict=False 加载（可能存在权重未正确加载的风险）")
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        
        model = model.to(self.device)
        
        return model
    
    def preprocess_image(self, image_path, is_watermark=False):
        """预处理图像"""
        # 加载图像
        if is_watermark:
            # 水印图片：转为灰度图
            image = Image.open(image_path).convert('L')
        else:
            # 载体图片：保持RGB
            image = Image.open(image_path).convert('RGB')
        
        # 变换
        if is_watermark:
            # 水印图片：Resize并平铺填充到水印尺寸
            transform = transforms.Compose([
                transforms.ToTensor(),  # 灰度图转为 (1, H, W)
                ResizeAndTile(config.watermark_size),
            ])
        else:
            # 载体图片：Resize到 watermark_size 的倍数以适配模型
            transform = transforms.Compose([
                transforms.ToTensor(),
                ResizeMultipleOf(config.watermark_size),
            ])
        
        return transform(image).unsqueeze(0)
    
    def postprocess_watermark(self, watermark_tensor, binarize=False):
        """后处理提取的水印"""
        # 移除batch维度并转为numpy
        watermark = watermark_tensor.squeeze(0).cpu().numpy()
        
        # 如果是单通道 (1, H, W)，转为 (H, W)
        if watermark.shape[0] == 1:
            watermark = watermark.squeeze(0)
        else:
            # 多通道，转置为 (H, W, C)
            watermark = np.transpose(watermark, (1, 2, 0))
        
        # 提取时是否进行二值化
        if binarize:
            watermark = (watermark > 0.5).astype(np.float32)
        
        # 缩放到 [0, 255]
        watermark = (watermark * 255).astype(np.uint8)
        
        return watermark
    
    def repair_watermark(self, watermark_array, methods=['denoise', 'sharpen']):
        """对提取出的水印进行修复处理"""
        return ImageRepairer.repair(watermark_array, methods=methods)
    
    def extract(self, image_path, output_path=None, return_confidence=False, binarize=False, repair=False):
        """
        从图像中提取水印
        
        输入:
            image_path: 含水印图像路径
            output_path: 输出水印图像路径（可选）
            return_confidence: 是否返回置信度
            binarize: 是否二值化输出
            repair: 是否进行修复处理
        
        返回:
            watermark: 提取的水印图像 (PIL.Image)
            confidence: 置信度（如果return_confidence为True）
        """
        # 预处理
        image_tensor = self.preprocess_image(image_path, is_watermark=False).to(self.device)
        
        # 提取水印
        with torch.no_grad():
            extracted_wm, confidence = self.model.decode(image_tensor)
        
        # 后处理
        watermark_array = self.postprocess_watermark(extracted_wm, binarize=binarize)
        
        # 修复处理
        if repair:
            repair_methods = ['denoise', 'sharpen']
            if binarize:
                repair_methods.extend(['otsu', 'morph'])
            watermark_array = self.repair_watermark(watermark_array, methods=repair_methods)
            
        # 根据维度判断是灰度还是彩色
        if watermark_array.ndim == 2:
            watermark_image = Image.fromarray(watermark_array, mode='L')
        else:
            watermark_image = Image.fromarray(watermark_array)
        
        # 保存
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            watermark_image.save(output_path)
            print(f"水印已保存到: {output_path}")
        
        if return_confidence:
            return watermark_image, confidence.item()
        return watermark_image
    
    def embed(self, image_path, watermark_path, output_path=None):
        """
        将水印嵌入到图像
        
        输入:
            image_path: 载体图像路径
            watermark_path: 水印图像路径
            output_path: 输出图像路径（可选）
        
        返回:
            watermarked_image: 含水印图像 (PIL.Image)
        """
        # 预处理
        image_tensor = self.preprocess_image(image_path, is_watermark=False).to(self.device)
        watermark_tensor = self.preprocess_image(watermark_path, is_watermark=True).to(self.device)
        
        # 嵌入水印
        with torch.no_grad():
            watermarked = self.model.encode(image_tensor, watermark_tensor)
        
        # 后处理 (注意：含水印图像不应该被二值化)
        watermarked_array = self.postprocess_watermark(watermarked, binarize=False)
        watermarked_image = Image.fromarray(watermarked_array)
        
        # 保存
        if output_path:
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            watermarked_image.save(output_path)
            print(f"含水印图像已保存到: {output_path}")
        
        return watermarked_image
    
    def evaluate(self, original_image_path, watermarked_image_path, original_watermark_path):
        """
        评估水印系统性能
        
        返回:
            metrics: 包含PSNR, SSIM, NC, BER的字典
        """
        # 加载图像
        original_image = self.preprocess_image(original_image_path).to(self.device)
        watermarked_image = self.preprocess_image(watermarked_image_path).to(self.device)
        original_watermark = self.preprocess_image(original_watermark_path).to(self.device)
        
        # 提取水印
        with torch.no_grad():
            extracted_watermark, _ = self.model.decode(watermarked_image)
        
        # 计算指标
        metrics = {
            'psnr': calculate_psnr(original_image, watermarked_image),
            'ssim': calculate_ssim(original_image, watermarked_image),
            'nc': calculate_nc(original_watermark, extracted_watermark),
            'ber': calculate_ber(original_watermark, extracted_watermark)
        }
        
        return metrics


def main():
    parser = argparse.ArgumentParser(description='水印嵌入和提取工具')
    parser.add_argument('--mode', type=str, required=True, choices=['embed', 'extract', 'eval'],
                        help='模式: embed(嵌入), extract(提取), eval(评估)')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--watermark', type=str, help='水印图像路径（embed模式必需）')
    parser.add_argument('--output', type=str, help='输出图像路径')
    parser.add_argument('--device', type=str, default='cuda', help='设备: cuda 或 cpu')
    parser.add_argument('--binarize', action='store_true', help='是否对提取出的水印进行二值化处理')
    parser.add_argument('--repair', action='store_true', help='是否对提取出的水印进行修复处理')
    parser.add_argument('--log_dir', type=str, default=config.log_dir, help='日志输出目录')
    parser.add_argument('--no_log', action='store_true', help='禁用日志文件记录')

    args = parser.parse_args()

    # 启用日志记录（写入 log 目录，文件名带模式 + 时间戳）
    if not args.no_log:
        log_path = setup_logging('extract', log_dir=args.log_dir, suffix=args.mode)
        print(f"[日志] 提取日志将保存到: {log_path}")
        print('-' * 60)

    # 创建提取器
    extractor = WatermarkExtractor(args.checkpoint, args.device)
    
    if args.mode == 'embed':
        if not args.watermark:
            parser.error('embed模式需要提供--watermark参数')
        
        watermarked = extractor.embed(args.image, args.watermark, args.output)
        print(f"水印嵌入完成")
        
    elif args.mode == 'extract':
        result = extractor.extract(args.image, args.output, return_confidence=True, binarize=args.binarize, repair=args.repair)
        if isinstance(result, tuple):
            watermark, confidence = result
            print(f"水印提取完成，置信度: {confidence:.4f}")
        else:
            print(f"水印提取完成")
            
    elif args.mode == 'eval':
        if not args.watermark:
            parser.error('eval模式需要提供--watermark参数')
        
        metrics = extractor.evaluate(args.image, args.image, args.watermark)
        print("\n评估结果:")
        print(f"  PSNR: {metrics['psnr']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f}")
        print(f"  NC:   {metrics['nc']:.4f}")
        print(f"  BER:  {metrics['ber']:.4f}")


if __name__ == '__main__':
    main()
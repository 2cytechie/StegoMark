import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import torchvision.transforms.functional as TF
import numpy as np


class STEFunction(torch.autograd.Function):
    """Straight-Through Estimator for rounding."""
    @staticmethod
    def forward(ctx, input):
        return torch.round(input)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def ste_round(x):
    return STEFunction.apply(x)


class RGB2YCbCr(nn.Module):
    """RGB to YCbCr color space conversion."""
    def __init__(self):
        super(RGB2YCbCr, self).__init__()
        matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ])
        self.register_buffer('matrix', matrix)
        self.register_buffer('shift', torch.tensor([0., 128., 128.]))

    def forward(self, x):
        # x: (B, 3, H, W) in [0, 1]
        x = x * 255.0
        x = x.permute(0, 2, 3, 1)
        x = torch.matmul(x, self.matrix.t()) + self.shift
        x = x.permute(0, 3, 1, 2)
        return x


class YCbCr2RGB(nn.Module):
    """YCbCr to RGB color space conversion."""
    def __init__(self):
        super(YCbCr2RGB, self). __init__()
        matrix = torch.tensor([
            [1.0, 0.0, 1.402],
            [1.0, -0.344136, -0.714136],
            [1.0, 1.772, 0.0]
        ])
        self.register_buffer('matrix', matrix)
        self.register_buffer('shift', torch.tensor([0., 128., 128.]))

    def forward(self, x):
        # x: (B, 3, H, W)
        x = x.permute(0, 2, 3, 1) - self.shift
        x = torch.matmul(x, self.matrix.t())
        x = x.permute(0, 3, 1, 2)
        return torch.clamp(x / 255.0, 0, 1)


class DCT8x8(nn.Module):
    """Differentiable Discrete Cosine Transform (DCT) on 8x8 blocks."""
    def __init__(self):
        super(DCT8x8, self).__init__()
        tensor = torch.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                if i == 0:
                    tensor[i, j] = 1.0 / np.sqrt(8)
                else:
                    tensor[i, j] = np.sqrt(2.0 / 8.0) * np.cos((2 * j + 1) * i * np.pi / 16.0)
        self.register_buffer('tensor', tensor)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        x = x - 128.0
        
        # Split into 8x8 blocks
        x = x.view(b, c, h // 8, 8, w // 8, 8)
        x = x.permute(0, 1, 2, 4, 3, 5) # (B, C, H//8, W//8, 8, 8)
        
        # Apply DCT: T * x * T^T
        result = torch.matmul(self.tensor, x)
        result = torch.matmul(result, self.tensor.t())
        
        return result


class IDCT8x8(nn.Module):
    """Differentiable Inverse Discrete Cosine Transform (IDCT) on 8x8 blocks."""
    def __init__(self):
        super(IDCT8x8, self).__init__()
        tensor = torch.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                if i == 0:
                    tensor[i, j] = 1.0 / np.sqrt(8)
                else:
                    tensor[i, j] = np.sqrt(2.0 / 8.0) * np.cos((2 * j + 1) * i * np.pi / 16.0)
        self.register_buffer('tensor', tensor)

    def forward(self, x):
        # x: (B, C, H//8, W//8, 8, 8)
        b, c, h_blocks, w_blocks, _, _ = x.shape
        
        # Apply IDCT: T^T * x * T
        result = torch.matmul(self.tensor.t(), x)
        result = torch.matmul(result, self.tensor)
        
        # Merge blocks
        result = result.permute(0, 1, 2, 4, 3, 5) # (B, C, H//8, 8, W//8, 8)
        result = result.contiguous().view(b, c, h_blocks * 8, w_blocks * 8)
        
        return result + 128.0


class DiffJPEG(nn.Module):
    """Differentiable JPEG simulator."""
    def __init__(self, quality=80):
        super(DiffJPEG, self).__init__()
        self.quality = quality
        self.rgb2ycbcr = RGB2YCbCr()
        self.ycbcr2rgb = YCbCr2RGB()
        self.dct = DCT8x8()
        self.idct = IDCT8x8()
        
        # Standard JPEG quantization tables
        y_table = torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99]
        ], dtype=torch.float32)
        
        c_table = torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99]
        ], dtype=torch.float32)
        
        self.register_buffer('y_table', y_table)
        self.register_buffer('c_table', c_table)

    def get_q_matrix(self, quality):
        if quality < 50:
            scale = 5000 / quality
        else:
            scale = 200 - 2 * quality
        
        y_q = torch.clamp(torch.floor((self.y_table * scale + 50) / 100), min=1)
        c_q = torch.clamp(torch.floor((self.c_table * scale + 50) / 100), min=1)
        return y_q, c_q

    def forward(self, x, quality=None):
        if quality is None:
            quality = self.quality
            
        b, c, h, w = x.shape
        
        # 1. Pad to multiple of 8
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')
        
        # 2. RGB to YCbCr
        x_ycbcr = self.rgb2ycbcr(x)
        
        # 3. DCT
        x_dct = self.dct(x_ycbcr) # (B, 3, H//8, W//8, 8, 8)
        
        # 4. Quantization
        y_q, c_q = self.get_q_matrix(quality)
        
        # Apply quantization to Y channel and CbCr channels
        x_dct_y = x_dct[:, 0:1, ...] / y_q
        x_dct_c = x_dct[:, 1:3, ...] / c_q
        
        # Differentiable rounding
        x_dct_y = ste_round(x_dct_y)
        x_dct_c = ste_round(x_dct_c)
        
        # 5. Dequantization
        x_dct_y = x_dct_y * y_q
        x_dct_c = x_dct_c * c_q
        
        x_dct_quant = torch.cat([x_dct_y, x_dct_c], dim=1)
        
        # 6. IDCT
        x_ycbcr_rec = self.idct(x_dct_quant)
        
        # 7. YCbCr to RGB
        x_rec = self.ycbcr2rgb(x_ycbcr_rec)
        
        # 8. Crop back to original size
        if pad_h > 0 or pad_w > 0:
            x_rec = x_rec[:, :, :h, :w]
            
        return x_rec


class AttackSimulator(nn.Module):
    """攻击模拟器 - 模拟各种图像攻击"""
    
    def __init__(
        self,
        prob: float = 0.5,
        jpeg_quality_range: tuple = (50, 90),
        noise_std_range: tuple = (0.01, 0.05),
        blur_kernel_range: tuple = (3, 7),
        crop_scale_range: tuple = (0.7, 0.95),
        rotate_angle_range: tuple = (-15, 15),
        brightness_range: tuple = (0.8, 1.2),
        contrast_range: tuple = (0.8, 1.2)
    ):
        super(AttackSimulator, self).__init__()
        self.prob = prob
        self.jpeg_quality_range = jpeg_quality_range
        self.noise_std_range = noise_std_range
        self.blur_kernel_range = blur_kernel_range
        self.crop_scale_range = crop_scale_range
        self.rotate_angle_range = rotate_angle_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.diff_jpeg = DiffJPEG()
    
    def forward(self, x, combined=False):
        """
        输入: 图像 (B, C, H, W)
        输出: 攻击后的图像 (B, C, H, W)
        注意: 训练时随机应用攻击，推理时直接返回原图
        """
        if not self.training or random.random() > self.prob:
            return x
        
        if combined:
            # 随机应用 2-3 种攻击
            num_attacks = random.randint(2, 3)
            return self.combined_attack(x, num_attacks=num_attacks)
        
        # 随机选择单一攻击类型
        attack_types = ['blur', 'noise', 'jpeg', 'crop', 'rotate', 'color', 'dropout']
        attack_type = random.choice(attack_types)
        
        if attack_type == 'blur':
            return self.gaussian_blur(x)
        elif attack_type == 'noise':
            return self.gaussian_noise(x)
        elif attack_type == 'jpeg':
            return self.jpeg_compression(x)
        elif attack_type == 'crop':
            return self.random_crop_resize(x)
        elif attack_type == 'rotate':
            return self.random_rotate(x)
        elif attack_type == 'color':
            return self.color_jitter(x)
        elif attack_type == 'dropout':
            return self.dropout(x)
        
        return x
    
    def gaussian_blur(self, x):
        """高斯模糊"""
        kernel_size = random.choice([3, 5, 7])
        sigma = random.uniform(0.5, 2.0)
        return TF.gaussian_blur(x, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])
    
    def gaussian_noise(self, x):
        """高斯噪声"""
        noise_std = random.uniform(*self.noise_std_range)
        noise = torch.randn_like(x) * noise_std
        return torch.clamp(x + noise, 0, 1)
    
    def jpeg_compression(self, x):
        """JPEG压缩模拟"""
        # 模拟JPEG压缩：降低质量并添加量化噪声
        quality = random.randint(*self.jpeg_quality_range)
        return self.diff_jpeg(x, quality=quality)
    
    def random_crop_resize(self, x):
        """随机裁剪并将右下角填充为0"""
        scale = random.uniform(*self.crop_scale_range)
        return self.random_crop_resize_custom(x, scale)
    
    def random_crop_resize_custom(self, x, scale):
        """指定比例裁剪并将右下角填充为0"""
        b, c, h, w = x.shape
        new_h, new_w = int(h * scale), int(w * scale)
        
        # 随机裁剪位置
        top = random.randint(0, h - new_h) if h > new_h else 0
        left = random.randint(0, w - new_w) if w > new_w else 0
        
        # 裁剪并填充
        cropped = x[:, :, top:top+new_h, left:left+new_w]
        padded = torch.zeros_like(x)
        padded[:, :, :new_h, :new_w] = cropped
        return padded
    
    def random_rotate(self, x):
        """随机旋转"""
        angle = random.uniform(*self.rotate_angle_range)
        return self._rotate(x, angle)
    
    def _rotate(self, x, angle):
        """旋转图像"""
        # 使用affine_grid进行旋转
        theta = torch.tensor([
            [torch.cos(torch.tensor(angle * 3.14159 / 180)), -torch.sin(torch.tensor(angle * 3.14159 / 180)), 0],
            [torch.sin(torch.tensor(angle * 3.14159 / 180)), torch.cos(torch.tensor(angle * 3.14159 / 180)), 0]
        ], dtype=x.dtype, device=x.device).unsqueeze(0).repeat(x.size(0), 1, 1)
        
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, mode='bilinear', padding_mode='zeros')
    
    def color_jitter(self, x):
        """颜色抖动"""
        brightness = random.uniform(*self.brightness_range)
        contrast = random.uniform(*self.contrast_range)
        
        # 亮度调整
        x = torch.clamp(x * brightness, 0, 1)
        # 对比度调整
        mean = x.mean(dim=[2, 3], keepdim=True)
        x = torch.clamp((x - mean) * contrast + mean, 0, 1)
        
        return x
    
    def dropout(self, x):
        """随机丢弃像素（模拟遮挡）"""
        b, c, h, w = x.shape
        mask_size = random.randint(h // 8, h // 4)
        
        # 创建mask
        mask = torch.ones_like(x)
        top = random.randint(0, h - mask_size)
        left = random.randint(0, w - mask_size)
        mask[:, :, top:top+mask_size, left:left+mask_size] = 0
        
        return x * mask
    
    def combined_attack(self, x, num_attacks=2):
        """组合攻击"""
        attacks = [
            self.gaussian_blur,
            self.gaussian_noise,
            self.jpeg_compression,
            self.random_crop_resize,
            self.random_rotate,
            self.color_jitter,
            self.dropout
        ]
        
        selected_attacks = random.sample(attacks, min(num_attacks, len(attacks)))
        for attack in selected_attacks:
            x = attack(x)
        
        return torch.clamp(x, 0, 1)

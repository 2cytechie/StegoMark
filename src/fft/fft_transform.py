import torch
import torch.nn as nn
import torch.fft

class FFT2D(nn.Module):
    """
    2D 傅里叶变换模块
    返回幅度谱和相位谱
    """
    def __init__(self):
        super(FFT2D, self).__init__()

    def forward(self, x):
        """
        x: (B, C, H, W)
        returns: 
            magnitude: (B, C, H, W)
            phase: (B, C, H, W)
        """
        # 计算 2D FFT
        fft = torch.fft.fft2(x, norm='ortho')
        # 移位，使低频位于中心
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        
        # 提取幅度谱和相位谱
        magnitude = torch.abs(fft_shifted)
        phase = torch.angle(fft_shifted)
        
        return magnitude, phase

class IFFT2D(nn.Module):
    """
    2D 逆傅里叶变换模块
    根据幅度谱和相位谱重构图像
    """
    def __init__(self):
        super(IFFT2D, self).__init__()

    def forward(self, magnitude, phase):
        """
        magnitude: (B, C, H, W)
        phase: (B, C, H, W)
        returns: (B, C, H, W)
        """
        # 合并幅度谱和相位谱为复数张量
        # exp(i * phase) = cos(phase) + i * sin(phase)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        fft_shifted = torch.complex(real, imag)
        
        # 逆移位
        fft = torch.fft.ifftshift(fft_shifted, dim=(-2, -1))
        # 2D 逆 FFT
        x_reconstructed = torch.fft.ifft2(fft, norm='ortho')
        
        # 只保留实部（输入图像通常是实数）
        return torch.real(x_reconstructed)

def test_fft_transform():
    """单元测试：验证 FFT -> IFFT 的重构精度"""
    fft_module = FFT2D()
    ifft_module = IFFT2D()
    
    # 创建随机图像 (B, C, H, W)
    x = torch.rand(2, 3, 64, 64)
    
    # 变换
    mag, phase = fft_module(x)
    # 逆变换
    x_rec = ifft_module(mag, phase)
    
    # 计算误差
    error = torch.mean(torch.abs(x - x_rec))
    print(f"FFT -> IFFT 重构误差 (Mean Absolute Error): {error.item():.2e}")
    
    if error < 1e-6:
        print("测试通过！")
    else:
        print("测试失败：重构误差过大。")

if __name__ == "__main__":
    test_fft_transform()

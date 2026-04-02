import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np


class DWT2D(nn.Module):
    """2D离散小波变换层，支持多级分解"""
    
    def __init__(self, wavelet='haar', levels=1):
        super(DWT2D, self).__init__()
        self.wavelet = wavelet
        self.levels = levels
        
        # 获取小波滤波器系数
        w = pywt.Wavelet(wavelet)
        
        # 分解滤波器
        dec_lo = torch.tensor(w.dec_lo, dtype=torch.float32)
        dec_hi = torch.tensor(w.dec_hi, dtype=torch.float32)
        
        # 构建2D滤波器
        # LL: 低通-低通, LH: 低通-高通, HL: 高通-低通, HH: 高通-高通
        self.register_buffer('ll_filter', self._create_filter(dec_lo, dec_lo))
        self.register_buffer('lh_filter', self._create_filter(dec_lo, dec_hi))
        self.register_buffer('hl_filter', self._create_filter(dec_hi, dec_lo))
        self.register_buffer('hh_filter', self._create_filter(dec_hi, dec_hi))
    
    def _create_filter(self, row_filter, col_filter):
        """创建2D滤波器"""
        # 外积创建2D滤波器
        filter_2d = torch.outer(row_filter, col_filter)
        return filter_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    
    def _single_level_dwt(self, x):
        """单层DWT分解 - 使用Haar小波的精确实现以确保极小误差"""
        b, c, h, w = x.shape
        
        # 确保尺寸是偶数
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode='reflect')
        
        if self.wavelet == 'haar':
            x00 = x[:, :, 0::2, 0::2]
            x01 = x[:, :, 0::2, 1::2]
            x10 = x[:, :, 1::2, 0::2]
            x11 = x[:, :, 1::2, 1::2]
            
            ll = (x00 + x01 + x10 + x11) / 2.0
            lh = (x00 - x01 + x10 - x11) / 2.0
            hl = (x00 + x01 - x10 - x11) / 2.0
            hh = (x00 - x01 - x10 + x11) / 2.0
            return ll, lh, hl, hh
        else:
            # 对于非Haar小波，使用滤波器
            filter_size = self.ll_filter.shape[-1]
            pad = filter_size // 2
            
            ll_f = self.ll_filter.repeat(c, 1, 1, 1)
            lh_f = self.lh_filter.repeat(c, 1, 1, 1)
            hl_f = self.hl_filter.repeat(c, 1, 1, 1)
            hh_f = self.hh_filter.repeat(c, 1, 1, 1)
            
            x_padded = F.pad(x, (pad, pad-1 if filter_size%2==0 else pad, 
                                 pad, pad-1 if filter_size%2==0 else pad), mode='reflect')
            
            ll = F.conv2d(x_padded, ll_f, stride=2, groups=c)
            lh = F.conv2d(x_padded, lh_f, stride=2, groups=c)
            hl = F.conv2d(x_padded, hl_f, stride=2, groups=c)
            hh = F.conv2d(x_padded, hh_f, stride=2, groups=c)
            return ll, lh, hl, hh

    def forward(self, x):
        """
        输入: (B, C, H, W)
        输出: 包含各级系数的列表 [LL_n, (LH_n, HL_n, HH_n), ..., (LH_1, HL_1, HH_1)]
        """
        coeffs = []
        last_ll = x
        
        for i in range(self.levels):
            ll, lh, hl, hh = self._single_level_dwt(last_ll)
            coeffs.append((lh, hl, hh))
            last_ll = ll
            
        # 将最后一级的LL放到列表最前面
        result = [last_ll] + coeffs[::-1]
        return result

    def decompose(self, x):
        """兼容性方法：分解并平坦化输出"""
        coeffs_list = self.forward(x)
        # 这种方式返回的是一个嵌套结构，对于多级来说比较复杂
        # 为了配合后续Encoder，我们可能需要一种固定的拼接方式或者直接返回列表
        return coeffs_list


class IDWT2D(nn.Module):
    """2D逆离散小波变换层，支持多级重构"""
    
    def __init__(self, wavelet='haar', levels=1):
        super(IDWT2D, self).__init__()
        self.wavelet = wavelet
        self.levels = levels
        
        # 获取小波滤波器系数
        w = pywt.Wavelet(wavelet)
        
        # 重构滤波器 (注意：PyTorch conv_transpose2d 使用的是 rec 滤波器)
        rec_lo = torch.tensor(w.rec_lo, dtype=torch.float32)
        rec_hi = torch.tensor(w.rec_hi, dtype=torch.float32)
        
        # 构建2D重构滤波器
        self.register_buffer('ll_filter', self._create_filter(rec_lo, rec_lo))
        self.register_buffer('lh_filter', self._create_filter(rec_lo, rec_hi))
        self.register_buffer('hl_filter', self._create_filter(rec_hi, rec_lo))
        self.register_buffer('hh_filter', self._create_filter(rec_hi, rec_hi))
    
    def _create_filter(self, row_filter, col_filter):
        """创建2D滤波器"""
        filter_2d = torch.outer(row_filter, col_filter)
        return filter_2d.unsqueeze(0).unsqueeze(0)
    
    def _single_level_idwt(self, ll, lh, hl, hh):
        """单层IDWT重构 - 使用Haar小波的精确实现以确保极小误差"""
        b, c, h, w = ll.shape
        
        if self.wavelet == 'haar':
            res = torch.zeros((b, c, h * 2, w * 2), device=ll.device, dtype=ll.dtype)
            res[:, :, 0::2, 0::2] = (ll + lh + hl + hh) / 2.0
            res[:, :, 0::2, 1::2] = (ll - lh + hl - hh) / 2.0
            res[:, :, 1::2, 0::2] = (ll + lh - hl - hh) / 2.0
            res[:, :, 1::2, 1::2] = (ll - lh - hl + hh) / 2.0
            return res
        else:
            # 对于非Haar小波，使用转置卷积
            ll_f = self.ll_filter.repeat(c, 1, 1, 1)
            lh_f = self.lh_filter.repeat(c, 1, 1, 1)
            hl_f = self.hl_filter.repeat(c, 1, 1, 1)
            hh_f = self.hh_filter.repeat(c, 1, 1, 1)
            
            filter_size = ll_f.shape[-1]
            padding = filter_size - 1
            
            rec_ll = F.conv_transpose2d(ll, ll_f, stride=2, groups=c, padding=padding // 2)
            rec_lh = F.conv_transpose2d(lh, lh_f, stride=2, groups=c, padding=padding // 2)
            rec_hl = F.conv_transpose2d(hl, hl_f, stride=2, groups=c, padding=padding // 2)
            rec_hh = F.conv_transpose2d(hh, hh_f, stride=2, groups=c, padding=padding // 2)
            
            res = rec_ll + rec_lh + rec_hl + rec_hh
            
            target_h, target_w = h * 2, w * 2
            curr_h, curr_w = res.shape[-2:]
            diff_h, diff_w = curr_h - target_h, curr_w - target_w
            res = res[:, :, diff_h//2:diff_h//2+target_h, diff_w//2:diff_w//2+target_w]
            return res

    def forward(self, coeffs_list):
        """
        输入: 包含各级系数的列表 [LL_n, (LH_n, HL_n, HH_n), ..., (LH_1, HL_1, HH_1)]
        输出: 重构图像 (B, C, H, W)
        """
        last_ll = coeffs_list[0]
        details = coeffs_list[1:]
        
        for lh, hl, hh in details:
            # 确保 last_ll 的尺寸与当前层级的细节子带匹配 (解决多级分解中奇数尺寸导致的填充不一致)
            curr_h, curr_w = last_ll.shape[-2:]
            target_h, target_w = lh.shape[-2:]
            
            if curr_h != target_h or curr_w != target_w:
                last_ll = last_ll[:, :, :target_h, :target_w]
                
            last_ll = self._single_level_idwt(last_ll, lh, hl, hh)
            
        return last_ll


class DWTTransform(nn.Module):
    """DWT变换工具类，支持多级"""
    
    def __init__(self, wavelet='haar', levels=1):
        super(DWTTransform, self).__init__()
        self.wavelet = wavelet
        self.levels = levels
        
        self.dwt = DWT2D(wavelet, levels)
        self.idwt = IDWT2D(wavelet, levels)
    
    def forward(self, x):
        """分解为多级系数列表"""
        return self.dwt(x)
    
    def inverse(self, coeffs_list):
        """从系数列表重构"""
        return self.idwt(coeffs_list)
    
    def decompose(self, x):
        """分解为四个子带"""
        return self.dwt.decompose(x)
    
    def compose(self, ll, lh, hl, hh):
        """将四个子带合成为DWT输出格式"""
        return torch.cat([ll, lh, hl, hh], dim=1)


def test_dwt():
    """测试DWT模块"""
    # 创建测试数据
    levels = 2
    x = torch.randn(2, 3, 64, 64)
    
    # DWT变换
    dwt = DWT2D('haar', levels=levels)
    coeffs = dwt(x)
    print(f"DWT输出层级: {len(coeffs)-1}")
    
    # 逆变换
    idwt = IDWT2D('haar', levels=levels)
    reconstructed = idwt(coeffs)
    print(f"重构形状: {reconstructed.shape}")  # (2, 3, 64, 64)
    
    # 计算重构误差
    error = torch.mean(torch.abs(x - reconstructed))
    print(f"重构误差: {error.item():.10f}")


if __name__ == "__main__":
    test_dwt()
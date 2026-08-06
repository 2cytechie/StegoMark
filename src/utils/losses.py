import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class PerceptualLoss(nn.Module):
    """感知损失 - 使用VGG特征"""
    
    def __init__(self, layers=['relu1_2', 'relu2_2', 'relu3_3'], weights=None):
        super(PerceptualLoss, self).__init__()
        
        # 加载预训练的VGG16
        vgg = models.vgg16(pretrained=True).features
        
        # 冻结参数
        for param in vgg.parameters():
            param.requires_grad = False
        
        self.vgg = vgg
        self.layers = layers
        
        # 层名到索引的映射
        self.layer_name_mapping = {
            'relu1_2': 3,
            'relu2_2': 8,
            'relu3_3': 15,
            'relu4_3': 22,
            'relu5_3': 29
        }
        
        # 权重
        if weights is None:
            self.weights = [1.0] * len(layers)
        else:
            self.weights = weights
    
    def forward(self, pred, target):
        """
        计算感知损失
        支持单通道输入（自动复制为3通道送入VGG）
        """
        # 确保输入范围在[0, 1]
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        # 如果是单通道，复制为3通道
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
        if target.shape[1] == 1:
            target = target.repeat(1, 3, 1, 1)
        
        loss = 0.0
        x = pred
        y = target
        
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            
            # 检查是否是目标层
            layer_name = None
            for name, idx in self.layer_name_mapping.items():
                if i == idx:
                    layer_name = name
                    break
            
            if layer_name in self.layers:
                layer_idx = self.layers.index(layer_name)
                loss += self.weights[layer_idx] * F.mse_loss(x, y)
        
        return loss


class STNAlignmentLoss(nn.Module):
    """STN 对齐损失 - 让 theta 趋近单位阵"""
    
    def __init__(self):
        super(STNAlignmentLoss, self).__init__()
        
    def forward(self, theta):
        if theta is None:
            return 0.0
            
        # 目标是单位阵 [1, 0, 0], [0, 1, 0]
        identity = torch.tensor([
            [1, 0, 0],
            [0, 1, 0]
        ], dtype=theta.dtype, device=theta.device).unsqueeze(0).repeat(theta.size(0), 1, 1)
        
        return F.mse_loss(theta, identity)


class ECCGuidanceLoss(nn.Module):
    """ECC 引导损失 - 对关键位给予更高权重"""

    def __init__(self):
        super(ECCGuidanceLoss, self).__init__()

    def forward(self, pred, target, mask=None):
        if mask is None:
            return F.mse_loss(pred, target)

        # mask 中 1 表示 ECC 位，0 表示普通位（或根据需要调整权重）
        # 这里让 ECC 位的损失权重更高
        weights = 1.0 + mask * 4.0  # ECC 位权重为 5.0，普通位为 1.0
        loss = weights * (pred - target) ** 2
        return torch.mean(loss)


def _gaussian_window(window_size=11, sigma=1.5, channels=3):
    """生成 2D 高斯窗口用于 SSIM 计算"""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = g.unsqueeze(1) @ g.unsqueeze(0)
    w2d = w2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, window_size, window_size).contiguous()
    return w2d


def _ssim_torch(pred, target, max_val=1.0, window_size=11):
    """
    可微 SSIM 计算（支持反向传播），基于高斯窗口。
    输入: pred/target (B, C, H, W), 范围 [0, max_val]
    返回: SSIM 标量 (0~1)
    """
    C = pred.shape[1]
    kernel = _gaussian_window(window_size, channels=C).to(pred.device).type_as(pred)
    pad = window_size // 2

    mu1 = F.conv2d(pred, kernel, padding=pad, groups=C)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=C)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=pad, groups=C) - mu1_mu2

    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    """SSIM 损失 = 1 - SSIM，可直接参与反向传播"""

    def __init__(self, max_val=1.0, window_size=11):
        super(SSIMLoss, self).__init__()
        self.max_val = max_val
        self.window_size = window_size

    def forward(self, pred, target):
        # 输入截断到 [0, max_val]，避免数值越界
        pred = torch.clamp(pred, 0.0, self.max_val)
        target = torch.clamp(target, 0.0, self.max_val)
        ssim_val = _ssim_torch(pred, target, max_val=self.max_val, window_size=self.window_size)
        return 1.0 - ssim_val


class WatermarkLoss(nn.Module):
    """水印系统综合损失函数"""

    def __init__(
        self,
        lambda_image=1.0,
        lambda_watermark=1.0,
        lambda_sync=0.5,
        lambda_confidence=0.3,
        lambda_perceptual=0.1,
        lambda_stn=0.01,
        lambda_ecc=0.5,
        lambda_jnd=0.5,
        lambda_ssim=0.5,
        jnd_target_mean=0.3,
        use_perceptual=True
    ):
        super(WatermarkLoss, self).__init__()

        self.lambda_image = lambda_image
        self.lambda_watermark = lambda_watermark
        self.lambda_sync = lambda_sync
        self.lambda_confidence = lambda_confidence
        self.lambda_perceptual = lambda_perceptual
        self.lambda_stn = lambda_stn
        self.lambda_ecc = lambda_ecc
        self.lambda_jnd = lambda_jnd
        self.lambda_ssim = lambda_ssim
        self.jnd_target_mean = jnd_target_mean
        self.use_perceptual = use_perceptual

        # MSE损失
        self.mse_loss = nn.MSELoss()

        # SSIM 损失（直接优化结构相似性）
        self.ssim_loss = SSIMLoss(max_val=1.0, window_size=11)

        # STN对齐损失
        self.stn_loss = STNAlignmentLoss()

        # ECC引导损失
        self.ecc_loss = ECCGuidanceLoss()

        # 感知损失
        if use_perceptual:
            self.perceptual_loss = PerceptualLoss()
    
    def forward(
        self,
        original_image,
        watermarked_image,
        original_watermark,
        extracted_watermark,
        confidence,
        theta=None,
        ecc_mask=None,
        jnd_mask=None,
        no_attack=False
    ):
        """
        计算综合损失
        
        输入:
            original_image: 原始载体图像
            watermarked_image: 含水印图像
            original_watermark: 原始水印
            extracted_watermark: 提取的水印
            confidence: 置信度预测
            theta: STN 变换矩阵
            ecc_mask: ECC 位掩码
            jnd_mask: JND 掩膜 (B, 1, H, W)，用于正则化
            no_attack: 是否没有攻击
        """
        loss_dict = {}
        
        # 1. 图像失真损失
        loss_image = self.mse_loss(watermarked_image, original_image)
        loss_dict['image'] = loss_image.item()
        
        # 2. 水印提取损失 - 结合 MSE 和 BCE 增强对比度
        loss_wm_mse = self.mse_loss(extracted_watermark, original_watermark)
        # 确保输入在 [0, 1] 范围内，增加数值稳定性
        eps = 1e-7
        extracted_watermark_clamped = torch.clamp(extracted_watermark, eps, 1.0 - eps)
        loss_wm_bce = F.binary_cross_entropy(extracted_watermark_clamped, original_watermark)
        
        # 综合水印损失 (1:1 结合 MSE 和 BCE)
        loss_watermark = 0.5 * loss_wm_mse + 0.5 * loss_wm_bce
        loss_dict['watermark'] = loss_watermark.item()
        loss_dict['wm_mse'] = loss_wm_mse.item()
        loss_dict['wm_bce'] = loss_wm_bce.item()
        
        # 3. 同步损失
        if no_attack:
            loss_sync = loss_watermark
        else:
            loss_sync = F.relu(0.1 - loss_watermark)
        loss_dict['sync'] = loss_sync.item()
        
        # 4. 置信度损失
        with torch.no_grad():
            wm1_bin = (original_watermark > 0.5).float()
            wm2_bin = (extracted_watermark > 0.5).float()
            wm1_flat = wm1_bin.view(wm1_bin.size(0), -1)
            wm2_flat = wm2_bin.view(wm2_bin.size(0), -1)
            numerator = torch.sum(wm1_flat * wm2_flat, dim=1)
            denominator = torch.sqrt(torch.sum(wm1_flat ** 2, dim=1) * torch.sum(wm2_flat ** 2, dim=1))
            nc = numerator / (denominator + 1e-8)
            target_confidence = torch.where(nc > 0.8, nc, torch.zeros_like(nc)).view(-1, 1)
        
        loss_confidence = F.binary_cross_entropy(confidence, target_confidence)
        loss_dict['confidence'] = loss_confidence.item()
        
        # 5. 感知损失
        if self.use_perceptual:
            loss_perceptual = self.perceptual_loss(watermarked_image, original_image)
            loss_dict['perceptual'] = loss_perceptual.item()
        else:
            loss_perceptual = 0.0
            
        # 6. STN对齐损失
        loss_stn = self.stn_loss(theta) if theta is not None else torch.tensor(0.0, device=original_image.device)
        loss_dict['stn'] = loss_stn.item()
        
        # 7. ECC引导损失
        loss_ecc = self.ecc_loss(extracted_watermark, original_watermark, ecc_mask)
        loss_dict['ecc'] = loss_ecc.item()
        
        # 8. JND 正则化 —— 双向惩罚，防止 JND 网络通过缩小输出"偷懒"
        if jnd_mask is not None:
            # 双向惩罚：偏离目标均值（无论过大或过小）都会产生 loss
            # 修复原单向 ReLU 导致 JND 输出持续衰减、水印信号过弱的问题
            mean_activation = jnd_mask.mean()
            loss_jnd = (mean_activation - self.jnd_target_mean).abs()
            loss_dict['jnd'] = loss_jnd.item()
            loss_dict['jnd_mean'] = mean_activation.item()
        else:
            loss_jnd = 0.0

        # 9. SSIM 损失 —— 直接优化结构相似性，弥补 MSE 不感知结构的问题
        if self.lambda_ssim > 0:
            loss_ssim = self.ssim_loss(watermarked_image, original_image)
            loss_dict['ssim'] = loss_ssim.item()
        else:
            loss_ssim = 0.0

        # 总损失
        total_loss = (
            self.lambda_image * loss_image +
            self.lambda_watermark * loss_watermark +
            self.lambda_sync * loss_sync +
            self.lambda_confidence * loss_confidence +
            self.lambda_perceptual * loss_perceptual +
            self.lambda_stn * loss_stn +
            self.lambda_ecc * loss_ecc +
            self.lambda_jnd * loss_jnd +
            self.lambda_ssim * loss_ssim
        )

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict


class ConfidenceLoss(nn.Module):
    """置信度损失 - 用于训练解码器预测水印存在概率"""
    
    def __init__(self):
        super(ConfidenceLoss, self).__init__()
        self.bce_loss = nn.BCELoss()
    
    def forward(self, confidence, has_watermark):
        """
        输入:
            confidence: 预测的置信度 (B, 1)
            has_watermark: 真实标签 (B, 1), 1表示有水印，0表示无
        """
        return self.bce_loss(confidence, has_watermark)


class ContrastiveLoss(nn.Module):
    """对比损失 - 用于区分有水印和无水印的图像"""
    
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    
    def forward(self, output1, output2, label):
        """
        输入:
            output1, output2: 两个输入的特征
            label: 1表示同类（都有水印或都无），0表示不同类
        """
        euclidean_distance = F.pairwise_distance(output1, output2)
        loss_contrastive = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +
            label * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )
        return loss_contrastive


def test_losses():
    """测试损失函数"""
    # 测试数据
    batch_size = 2
    original_image = torch.rand(batch_size, 3, 64, 64)
    watermarked_image = original_image + torch.randn(batch_size, 3, 64, 64) * 0.05
    watermarked_image = torch.clamp(watermarked_image, 0, 1)
    
    original_watermark = torch.rand(batch_size, 1, 64, 64)
    extracted_watermark = original_watermark + torch.randn(batch_size, 1, 64, 64) * 0.1
    extracted_watermark = torch.clamp(extracted_watermark, 0, 1)
    
    confidence = torch.rand(batch_size, 1)
    theta = torch.randn(batch_size, 2, 3)
    ecc_mask = torch.ones(batch_size, 1, 64, 64)
    
    print("测试损失函数:")
    
    # 测试综合损失
    criterion = WatermarkLoss(use_perceptual=False)
    total_loss, loss_dict = criterion(
        original_image,
        watermarked_image,
        original_watermark,
        extracted_watermark,
        confidence,
        theta=theta,
        ecc_mask=ecc_mask
    )
    
    print(f"总损失: {total_loss.item():.4f}")
    print(f"损失详情: {loss_dict}")


if __name__ == "__main__":
    test_losses()
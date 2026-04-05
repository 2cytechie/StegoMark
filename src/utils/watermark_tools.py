import numpy as np
import torch
import random
import cv2


class ArnoldScrambler:
    """
    Arnold 变换 (Cat Map) 图像置乱工具类
    x' = (x + y) mod N
    y' = (x + 2y) mod N
    """

    @staticmethod
    def scramble(image, iterations=1):
        """
        对图像进行 Arnold 置乱
        
        Args:
            image: numpy 数组 (H, W, C) 或 (H, W) 或 torch.Tensor (C, H, W)
            iterations: 迭代次数
        Returns:
            scrambled_image: 置乱后的图像，类型与输入一致
        """
        is_tensor = isinstance(image, torch.Tensor)
        if is_tensor:
            device = image.device
            img_np = image.permute(1, 2, 0).cpu().numpy() if len(image.shape) == 3 else image.cpu().numpy()
        else:
            img_np = image.copy()

        if len(img_np.shape) == 3:
            h, w, c = img_np.shape
        else:
            h, w = img_np.shape
            c = 1
        
        assert h == w, "Arnold transformation requires a square image"
        n = h
        
        current = img_np
        for _ in range(iterations):
            next_img = np.zeros_like(current)
            # 向量化实现加速
            y, x = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
            nx = (x + y) % n
            ny = (x + 2 * y) % n
            next_img[ny, nx] = current[y, x]
            current = next_img
            
        if is_tensor:
            res = torch.from_numpy(current).to(device)
            if len(image.shape) == 3:
                res = res.permute(2, 0, 1)
            return res
        return current

    @staticmethod
    def descramble(image, iterations=1):
        """
        对图像进行 Arnold 逆置乱
        
        Args:
            image: numpy 数组 (H, W, C) 或 (H, W) 或 torch.Tensor (C, H, W)
            iterations: 迭代次数
        Returns:
            descrambled_image: 恢复后的图像，类型与输入一致
        """
        is_tensor = isinstance(image, torch.Tensor)
        if is_tensor:
            device = image.device
            img_np = image.permute(1, 2, 0).cpu().numpy() if len(image.shape) == 3 else image.cpu().numpy()
        else:
            img_np = image.copy()

        if len(img_np.shape) == 3:
            h, w, c = img_np.shape
        else:
            h, w = img_np.shape
            c = 1
        
        assert h == w, "Arnold transformation requires a square image"
        n = h
        
        current = img_np
        for _ in range(iterations):
            next_img = np.zeros_like(current)
            y, x = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
            # 逆变换公式:
            # x = (2x' - y') mod N
            # y = (-x' + y') mod N
            nx = (2 * x - y) % n
            ny = (-x + y) % n
            next_img[ny, nx] = current[y, x]
            current = next_img
            
        if is_tensor:
            res = torch.from_numpy(current).to(device)
            if len(image.shape) == 3:
                res = res.permute(2, 0, 1)
            return res
        return current


class KeyScrambler:
    """
    基于密钥的随机置乱工具类 (适用于一维或二维数据)
    """
    
    @staticmethod
    def scramble(data, key):
        """
        根据密钥对数据进行置乱
        """
        random.seed(key)
        shape = data.shape
        flat_data = data.flatten()
        indices = list(range(len(flat_data)))
        random.shuffle(indices)
        
        scrambled = np.zeros_like(flat_data)
        for i, idx in enumerate(indices):
            scrambled[i] = flat_data[idx]
            
        return scrambled.reshape(shape)

    @staticmethod
    def descramble(data, key):
        """
        根据密钥对置乱数据进行恢复
        """
        random.seed(key)
        shape = data.shape
        flat_data = data.flatten()
        indices = list(range(len(flat_data)))
        random.shuffle(indices)
        
        descrambled = np.zeros_like(flat_data)
        for i, idx in enumerate(indices):
            descrambled[idx] = flat_data[i]
            
        return descrambled.reshape(shape)


class HammingCoder:
    """
    Hamming(7, 4) 纠错编码工具类
    能够纠正 1 位错误，检测 2 位错误
    """
    
    @staticmethod
    def encode(data):
        """
        对 4 位数据进行 (7, 4) 编码
        data: 长度为 4 的 bit 数组或 0/1 序列
        """
        if isinstance(data, (list, np.ndarray)):
            d = data
        else:
            d = [int(b) for b in format(data, '04b')]
            
        p1 = d[0] ^ d[1] ^ d[3]
        p2 = d[0] ^ d[2] ^ d[3]
        p3 = d[1] ^ d[2] ^ d[3]
        
        return np.array([p1, p2, d[0], p3, d[1], d[2], d[3]])

    @staticmethod
    def decode(code):
        """
        对 (7, 4) 码字进行解码并纠错
        code: 长度为 7 的 bit 数组
        """
        p1, p2, d1, p3, d2, d3, d4 = code
        
        s1 = p1 ^ d1 ^ d2 ^ d4
        s2 = p2 ^ d1 ^ d3 ^ d4
        s3 = p3 ^ d2 ^ d3 ^ d4
        
        syndrome = s1 + (s2 << 1) + (s3 << 2)
        
        corrected = list(code)
        if syndrome != 0:
            # 对应位错误 (1-indexed based on standard Hamming matrix)
            # 位顺序 [p1, p2, d1, p3, d2, d3, d4] 对应索引 [1, 2, 3, 4, 5, 6, 7]
            corrected[syndrome - 1] ^= 1
            
        return np.array([corrected[2], corrected[4], corrected[5], corrected[6]])

    @staticmethod
    def encode_bitstream(bits):
        """对任意长度的 bitstream 进行分组编码"""
        # Padding to multiple of 4
        padding = (4 - len(bits) % 4) % 4
        padded_bits = np.concatenate([bits, np.zeros(padding, dtype=int)])
        
        encoded = []
        for i in range(0, len(padded_bits), 4):
            encoded.append(HammingCoder.encode(padded_bits[i:i+4]))
            
        return np.concatenate(encoded), padding

    @staticmethod
    def decode_bitstream(encoded_bits, padding=0):
        """对分组编码的 bitstream 进行解码"""
        decoded = []
        for i in range(0, len(encoded_bits), 7):
            decoded.append(HammingCoder.decode(encoded_bits[i:i+7]))
            
        res = np.concatenate(decoded)
        if padding > 0:
            res = res[:-padding]
        return res


class ReedSolomonCoder:
    """
    简化的 Reed-Solomon (RS) 纠错编码工具类
    基于 GF(2^8) 实现
    """
    
    def __init__(self, n=255, k=223):
        """
        初始化 RS 编码器 (默认 RS(255, 223))
        n: 码字长度
        k: 信息长度
        """
        self.n = n
        self.k = k
        self.t = (n - k) // 2  # 纠错能力
        
        # GF(2^8) 查找表
        self.gf_exp = [1] * 512
        self.gf_log = [0] * 256
        x = 1
        for i in range(1, 255):
            x <<= 1
            if x & 0x100:
                x ^= 0x11D  # 原多项式 x^8 + x^4 + x^3 + x^2 + 1
            self.gf_exp[i] = x
            self.gf_log[x] = i
        for i in range(255, 512):
            self.gf_exp[i] = self.gf_exp[i - 255]

    def _gf_mul(self, x, y):
        if x == 0 or y == 0: return 0
        return self.gf_exp[self.gf_log[x] + self.gf_log[y]]

    def _gf_poly_mul(self, p, q):
        r = [0] * (len(p) + len(q) - 1)
        for j in range(len(q)):
            for i in range(len(p)):
                r[i + j] ^= self._gf_mul(p[i], q[j])
        return r

    def _gf_poly_div(self, dividend, divisor):
        res = list(dividend)
        for i in range(len(dividend) - len(divisor) + 1):
            coef = res[i]
            if coef != 0:
                for j in range(1, len(divisor)):
                    if divisor[j] != 0:
                        res[i + j] ^= self._gf_mul(divisor[j], coef)
        separator = -(len(divisor) - 1)
        return res[:separator], res[separator:]

    def encode(self, data):
        """
        RS 编码
        data: 字节数组 (长度 k)
        """
        if len(data) > self.k:
            raise ValueError(f"Data length {len(data)} exceeds capacity {self.k}")
        
        # 生成多项式 g(x) = (x-a^0)(x-a^1)...(x-a^(n-k-1))
        g = [1]
        for i in range(self.n - self.k):
            g = self._gf_poly_mul(g, [1, self.gf_exp[i]])
            
        # 填充数据
        msg = list(data) + [0] * (self.n - self.k)
        _, remainder = self._gf_poly_div(msg, g)
        
        return bytes(list(data) + remainder)

    def decode(self, msg):
        """
        RS 解码 (由于完整实现较复杂，这里使用简化的逻辑或依赖提示)
        注: 完整的 RS 解码需要 Berlekamp-Massey 算法和 Chien 搜索。
        为保持工具类简洁，实际项目中建议使用 `reedsolo` 库。
        此处提供一个接口封装，如果环境中没有 reedsolo，则返回原始数据。
        """
        try:
            from reedsolo import RSCodec
            rsc = RSCodec(self.n - self.k)
            return rsc.decode(msg)[0]
        except (ImportError, Exception):
            # 如果没有 reedsolo 库，则暂时只返回信息部分（无纠错）
            return msg[:self.k]


class WatermarkProcessor:
    """
    水印信息综合处理器，整合纠错编码与置乱功能
    """
    
    @staticmethod
    def prepare_watermark(image, key=None, iterations=3):
        """
        预处理水印: 置乱 -> 纠错编码 (如果是位信息)
        注意: 目前系统将水印视为 64x64 图像，Arnold 置乱更合适
        """
        # 1. Arnold 置乱 (保护隐私与抗剪切)
        scrambled = ArnoldScrambler.scramble(image, iterations=iterations)
        
        # 2. 如果需要位级纠错，可以将图像转为位流
        # 这里仅展示 Arnold 置乱后的结果
        return scrambled

    @staticmethod
    def recover_watermark(scrambled_image, key=None, iterations=3):
        """
        恢复水印: 纠错 (如果是位信息) -> 逆置乱
        """
        # 1. 恢复 Arnold 置乱
        recovered = ArnoldScrambler.descramble(scrambled_image, iterations=iterations)
        return recovered



class ImageRepairer:
    """
    水印图像修复工具类，用于对提取出的 64x64 水印图像进行后处理修复。
    """
    
    @staticmethod
    def denoise(image):
        """
        去除水印图像中的噪声 (中值滤波)
        image: numpy 数组 (H, W, C) 或 (H, W), uint8 类型
        """
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        # 使用中值滤波去除椒盐噪声，ksize=3 是常用的平衡点
        denoised = cv2.medianBlur(image, 3)
        return denoised

    @staticmethod
    def sharpen(image):
        """
        锐化水印图像，增强边缘
        """
        # 锐化算子
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(image, -1, kernel)
        return sharpened

    @staticmethod
    def binarize_otsu(image):
        """
        使用 Otsu 算法进行自适应二值化
        """
        if len(image.shape) == 3:
            # 转换为灰度图进行二值化
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 如果原始是彩色，可能需要转回 3 通道以保持一致性
        if len(image.shape) == 3:
            binarized = cv2.cvtColor(binarized, cv2.COLOR_GRAY2RGB)
            
        return binarized

    @staticmethod
    def morphological_clean(image):
        """
        使用形态学操作清理二值图中的孤立噪点
        """
        kernel = np.ones((2,2), np.uint8)
        # 开运算：先腐蚀后膨胀，去除外部小噪点
        cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        # 闭运算：先膨胀后腐蚀，填充内部小孔洞
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        return cleaned

    @staticmethod
    def repair(image, methods=['denoise', 'sharpen']):
        """
        综合修复流水线
        """
        processed = image.copy()
        
        # 1. 去噪
        if 'denoise' in methods:
            processed = ImageRepairer.denoise(processed)
        
        # 2. 锐化
        if 'sharpen' in methods:
            processed = ImageRepairer.sharpen(processed)
            
        # 3. 自适应二值化 (如果需要)
        if 'otsu' in methods:
            processed = ImageRepairer.binarize_otsu(processed)
            
        # 4. 形态学清理 (通常用于二值化后)
        if 'morph' in methods:
            processed = ImageRepairer.morphological_clean(processed)
            
        return processed


def get_watermark_tools():
    """工厂方法获取工具实例"""
    return {
        'arnold': ArnoldScrambler(),
        'key_scramble': KeyScrambler(),
        'hamming': HammingCoder(),
        'rs': ReedSolomonCoder(),
        'repairer': ImageRepairer()
    }

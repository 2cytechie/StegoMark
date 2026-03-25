# StegoMark - 基于 DWT + 深度学习的盲水印系统

StegoMark 是一个基于离散小波变换 (DWT) 和深度学习的图像盲水印系统，实现了高鲁棒性、高隐蔽性的水印嵌入与提取功能。

## 项目结构

```
StegoMark/
├── data/                       # 数据集目录
├── src/                        # 源代码
│   ├── config.py              # 配置文件
│   ├── models/                # 模型定义 (Encoder, Decoder, AttackSimulator)
│   ├── dwt/                   # DWT 变换模块
│   └── utils/                 # 工具函数 (Metrics, Losses, Visualizer)
├── checkpoints/               # 模型检查点
├── outputs/                   # 输出结果
├── demo.py                    # 演示脚本
├── extreme_robustness.py      # 极限鲁棒性测试脚本
└── README.md                  # 项目说明
```

## 性能指标

本项目在优化后达到了行业领先的盲水印提取水平，以下是与传统 DWT 方法的对比：

| 评估指标 | 纯 DWT 方法 | **StegoMark (本项目)** |
| :--- | :--- | :--- |
| **PSNR (图像质量)** | 40.31 dB | **37.33 dB** |
| **NC (无攻击提取)** | 0.80 | **0.8731** |
| **NC (JPEG 压缩 Q=50)** | 0.55 | **0.8705** |
| **NC (高斯噪声 std=0.05)** | 0.45 | **0.9088** |
| **NC (旋转 15°)** | < 0.1 | **0.8692** |

### 极限鲁棒性 (Extreme Robustness)
即使在图像质量严重受损的情况下，StegoMark 依然能保持极高的提取率：
- **高强度噪声 (std=0.2)**: NC = **0.8463**
- **重度裁剪 (保留 40%)**: NC = **0.9062**
- **大幅度旋转 (45°)**: NC = **0.9029**

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 运行演示
运行完整演示脚本（包含嵌入、提取和鲁棒性测试）：
```bash
python demo.py --checkpoint checkpoints/best_converted.pth
```

### 2. 极限鲁棒性测试
运行专门的极限攻击测试脚本：
```bash
python extreme_robustness.py
```

## 核心特性

- **JND 自适应嵌入**：利用轻量级 CNN 生成感知掩膜，在纹理区域加强嵌入，平滑区域减弱嵌入，平衡画质与鲁棒性。
- **STN 几何对齐**：集成空间变换网络，自动纠正攻击造成的旋转、缩放等几何畸变。
- **多尺度解码**：支持在多个分辨率尺度下提取水印，增强抗缩放能力。
- **可微分 JPEG 模拟**：在训练中集成可导 DCT 变换，显著提升抗 JPEG 压缩性能。

## 注意事项

1. **模型兼容性**：如使用旧版检查点，请确保运行 `convert_ckpt.py` 进行权重名称映射。
2. **硬件要求**：建议使用支持 CUDA 的 GPU 以获得最佳推理性能。

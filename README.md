\# 水下气体泄漏智能监测系统



基于 \*\*CNN 卷积神经网络 + 声谱图识别\*\* 的水下气体泄漏检测系统。通过将水下声学信号转换为对数梅尔声谱图，利用迁移学习训练的 ResNet18 模型实现高精度泄漏识别，准确率达 \*\*97.73%\*\*。



\## 项目背景



传统水下气体泄漏检测依赖人工巡检和压力传感器，存在以下痛点：

\- \*\*漏报率高\*\*：微小气泡泄漏难以被压力传感器捕捉

\- \*\*响应延迟大\*\*：依赖人工定期巡查，无法实时告警

\- \*\*环境干扰强\*\*：水下背景噪声复杂（水流、船只、海洋生物）



本系统利用\*\*被动声学监测\*\*原理——气体泄漏产生特征性气泡声、湍流声，通过深度学习模型自动识别声谱图中的泄漏模式。



\---



\## 技术方案



| 环节 | 方法 | 说明 |

|------|------|------|

| 数据采集 | 水听器阵列 | 实时采集水下音频（采样率 22.05kHz+） |

| 特征提取 | 对数梅尔声谱图 | STFT → Mel滤波器组 → 对数dB缩放 |

| 模型 | ResNet18（迁移学习） | 输入改为单通道灰度图，全连接层替换为二分类头 |

| 损失函数 | 加权交叉熵 | 处理正常/泄漏样本不平衡 |

| 界面 | Python tkinter | 支持音频文件上传、声谱图PNG识别、实时监测 |



\### 模型训练信息

\- \*\*数据集\*\*：330+ 张声谱图（泄漏气泡 160 张，正常噪声 170 张）

\- \*\*训练/验证划分\*\*：80% / 20%

\- \*\*训练轮数\*\*：30 epochs

\- \*\*最佳验证准确率\*\*：97.73%

\- \*\*测试集表现\*\*：50 张全新泄漏样本全部分类正确，置信度 > 99%



\---



\## 快速开始



\### 环境要求

Python 3.10+

PyTorch 2.x

torchvision

librosa

soundfile

opencv-python

matplotlib

tkinter

pyaudio（实时监测需要）



\### 安装

```bash

\# 克隆仓库

git clone https://github.com/YJY-lgtm/underwater-leak-detection.git

cd underwater-leak-detection



\# 安装依赖

pip install torch torchvision librosa soundfile numpy scipy scikit-learn matplotlib opencv-python pillow pyaudio

使用预训练模型

from model\_api import load\_model, predict\_single



model, transform = load\_model("best\_leak\_detector.pth")

result = predict\_single("path/to/spectrogram.png", model, transform)

print(result)  # {'label': 'leak', 'leak\_prob': 0.9999, 'normal\_prob': 0.0001}

运行桌面应用

python main.py

界面提供三个功能：



上传声谱图 PNG —— 直接识别已有声谱图



上传音频文件 —— WAV → 声谱图 → 识别



开始实时监测 —— 麦克风/水听器实时采集 → 持续识别

项目脚本

underwater\_leak\_project/

├── dataset/                     # 数据集

│   ├── train/leak/              # 训练集 - 泄漏声谱图

│   ├── train/normal/            # 训练集 - 正常背景噪声

│   ├── val/leak/                # 验证集 - 泄漏

│   ├── val/normal/              # 验证集 - 正常

│   └── test/leak/               # 测试集

├── best\_leak\_detector.pth       # 训练好的模型权重

├── train.py                     # 训练脚本

├── predict.py                   # 预测脚本

├── model\_api.py                 # 模型API（供外部调用）

├── main.py                      # 桌面应用主程序

├── realtime\_sim.py              # 实时监测模拟版

├── split\_data.py                # 数据集划分脚本

├── test\_env.py                  # 环境测试脚本

├── training\_curve.png           # 训练曲线图

└── README.md





作者

YJY

GitHub: @YJY-lgtm


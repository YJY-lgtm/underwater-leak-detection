import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, ttk
import threading
import time
import pyaudio
import queue

# ==================== 模型加载（全局，只加载一次） ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path="best_leak_detector.pth"):
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 2)
    )
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("模型加载成功")
    else:
        print(f"警告：未找到模型文件 {model_path}，将使用未训练的模型")
    model.to(device)
    model.eval()
    return model

model = load_model("best_leak_detector.pth")

# ==================== 图像预处理 ====================
png_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def predict_png(image_path):
    """直接识别PNG声谱图"""
    img = Image.open(image_path)
    img_tensor = png_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        leak_prob = probs[0][0].item() * 100   # 类别0 = leak
        normal_prob = probs[0][1].item() * 100  # 类别1 = normal
    if leak_prob > normal_prob:
        return "气泡泄漏", leak_prob
    else:
        return "正常水声", normal_prob

# ==================== 音频 → 声谱图 → 预测 ====================
def audio_to_spectrogram(y, sr, save_path="temp_spec.png"):
    """将音频数据转为声谱图PNG"""
    n_fft = 2048
    hop_length = 512
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    spec_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    spec_norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min()) * 255
    spec_norm = spec_norm.astype(np.uint8)
    spec_norm = np.flipud(spec_norm)
    img = Image.fromarray(spec_norm).convert("RGB")
    img = img.resize((1000, 400), Image.Resampling.LANCZOS)
    img.save(save_path)
    return save_path

def predict_audio_file(audio_path, sr=22050):
    """从音频文件预测"""
    y, sr = librosa.load(audio_path, sr=sr)
    # 取5秒片段，不够则补零
    target_len = sr * 5
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    spec_path = audio_to_spectrogram(y, sr)
    result, conf = predict_png(spec_path)
    return result, conf, spec_path

def predict_audio_chunk(y, sr):
    """预测一段音频数组（用于实时流）"""
    spec_path = audio_to_spectrogram(y, sr)
    return predict_png(spec_path)

# ==================== 主界面 ====================
class UnderwaterDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("水下气体泄漏智能监测系统")
        self.root.geometry("1000x750")
        self.root.resizable(False, False)
        self.bg_color = "#b3d9f2"
        self.root.configure(bg=self.bg_color)

        # 装饰画布
        self.deco_canvas = tk.Canvas(root, width=1000, height=750, bg=self.bg_color, highlightthickness=0)
        self.deco_canvas.place(x=0, y=0)
        self.draw_decoration()

        # 标题
        self.title_label = tk.Label(root, text="水下气体泄漏智能监测系统",
                                    font=("微软雅黑", 26, "bold"), 
                                    bg=self.bg_color, fg="#00284d")
        self.title_label.pack(pady=20)

        # 按钮行
        btn_frame = tk.Frame(root, bg=self.bg_color)
        btn_frame.pack(pady=5)
        
        style = ttk.Style()
        style.configure("TButton", font=("微软雅黑", 12), padding=8)
        
        self.upload_audio_btn = ttk.Button(btn_frame, text="上传音频文件", command=self.start_audio_detection)
        self.upload_audio_btn.pack(side="left", padx=10)
        
        self.upload_png_btn = ttk.Button(btn_frame, text="上传声谱图PNG", command=self.start_png_detection)
        self.upload_png_btn.pack(side="left", padx=10)
        
        self.realtime_btn = ttk.Button(btn_frame, text="开始实时监测", command=self.toggle_realtime)
        self.realtime_btn.pack(side="left", padx=10)

        # 声谱图显示
        self.spec_title = tk.Label(root, text="声谱图显示",
                                   font=("微软雅黑", 14), 
                                   bg=self.bg_color, fg="#00284d")
        self.spec_title.pack(pady=10, anchor="w", padx=50)

        self.spec_frame = tk.Frame(root, width=900, height=350, bg="white", relief="solid", bd=1)
        self.spec_frame.pack(padx=50)
        self.spec_label = tk.Label(self.spec_frame, text="请上传音频文件或声谱图PNG\n或点击\"开始实时监测\"",
                                   font=("微软雅黑", 12), bg="white", fg="#666666")
        self.spec_label.place(relx=0.5, rely=0.5, anchor="center")
        self.current_img = None

        # 结果
        self.result_label = tk.Label(root, text="检测结果：等待操作 | 置信度：0.00%",
                                      font=("微软雅黑", 16, "bold"), 
                                      bg=self.bg_color, fg="#00284d")
        self.result_label.pack(pady=15)

        # 实时监测状态
        self.realtime_status = tk.Label(root, text="实时监测：未启动",
                                        font=("微软雅黑", 10), bg=self.bg_color, fg="#555555")
        self.realtime_status.pack()
        
        self.is_monitoring = False
        self.audio_queue = queue.Queue()

    def draw_decoration(self):
        c = self.deco_canvas
        bubble_pos = [(30,80), (25,200), (35,350), (28,500), (32,620)]
        for x,y in bubble_pos:
            c.create_oval(x, y, x+18, y+18, outline="#ffffff", width=1, fill="")
            c.create_oval(x+5, y+5, x+10, y+10, outline="#ffffff", width=1, fill="")
        bubble_pos2 = [(950,120), (955,260), (948,400), (953,550), (950,650)]
        for x,y in bubble_pos2:
            c.create_oval(x, y, x+18, y+18, outline="#ffffff", width=1, fill="")
        flower_pos = [(20,150), (22,450), (25,580)]
        for x,y in flower_pos:
            for i in range(5):
                ang = i * 72; r = 12
                import math
                dx = r * math.cos(math.radians(ang))
                dy = r * math.sin(math.radians(ang))
                c.create_oval(x+dx-4, y+dy-4, x+dx+4, y+dy+4, fill="#e6f7ff", outline="#99cced")
            c.create_oval(x-3, y-3, x+3, y+3, fill="#80bfe8", outline="")
        flower_pos2 = [(960,180), (958,320), (962,480)]
        for x,y in flower_pos2:
            for i in range(5):
                ang = i * 72; r = 12
                import math
                dx = r * math.cos(math.radians(ang))
                dy = r * math.sin(math.radians(ang))
                c.create_oval(x+dx-4, y+dy-4, x+dx+4, y+dy+4, fill="#e6f7ff", outline="#99cced")
            c.create_oval(x-3, y-3, x+3, y+3, fill="#80bfe8", outline="")

    # ==================== PNG识别 ====================
    def start_png_detection(self):
        path = filedialog.askopenfilename(title="选择声谱图", filetypes=[("PNG图片", "*.png")])
        if not path:
            return
        self.result_label.config(text="检测结果：正在识别...")
        threading.Thread(target=self.png_worker, args=(path,), daemon=True).start()

    def png_worker(self, path):
        try:
            res, conf = predict_png(path)
            self.root.after(0, self.update_ui, res, conf, path)
        except Exception as e:
            self.root.after(0, self.update_ui, "识别失败", 0.0, "")
            print("PNG识别出错：", e)

    # ==================== 音频文件识别 ====================
    def start_audio_detection(self):
        path = filedialog.askopenfilename(title="选择音频文件", filetypes=[("WAV音频", "*.wav")])
        if not path:
            return
        self.result_label.config(text="检测结果：正在处理...")
        self.spec_label.config(text="正在生成声谱图...")
        threading.Thread(target=self.audio_worker, args=(path,), daemon=True).start()

    def audio_worker(self, path):
        try:
            res, conf, spec_path = predict_audio_file(path)
            self.root.after(0, self.update_ui, res, conf, spec_path)
        except Exception as e:
            self.root.after(0, self.update_ui, "检测失败", 0.0, "")
            print("音频检测出错：", e)

    # ==================== 实时监测 ====================
    def toggle_realtime(self):
        if not self.is_monitoring:
            self.start_realtime()
        else:
            self.stop_realtime()

    def start_realtime(self):
        self.is_monitoring = True
        self.realtime_btn.config(text="停止实时监测")
        self.realtime_status.config(text="实时监测：运行中...", fg="#009900")
        threading.Thread(target=self.realtime_worker, daemon=True).start()

    def stop_realtime(self):
        self.is_monitoring = False
        self.realtime_btn.config(text="开始实时监测")
        self.realtime_status.config(text="实时监测：已停止", fg="#555555")

    def realtime_worker(self):
        """模拟实时监测：每隔3秒从麦克风采集一段音频并预测"""
        # 实际部署时，这里换成真正的水听器音频流
        CHUNK = 1024
        FORMAT = pyaudio.paInt16
        CHANNELS = 1
        RATE = 22050
        RECORD_SECONDS = 3
        
        try:
            p = pyaudio.PyAudio()
            stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                            input=True, frames_per_buffer=CHUNK)
            
            while self.is_monitoring:
                frames = []
                for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                    if not self.is_monitoring:
                        break
                    data = stream.read(CHUNK)
                    frames.append(data)
                
                if not self.is_monitoring:
                    break
                
                # 将采集的音频数据转为numpy
                audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0
                
                res, conf = predict_audio_chunk(audio_data, RATE)
                self.root.after(0, self.update_realtime_result, res, conf)
                
            stream.stop_stream()
            stream.close()
            p.terminate()
        except Exception as e:
            self.root.after(0, self.update_realtime_result, f"麦克风错误: {e}", 0.0)
            print("实时监测出错：", e)

    def update_realtime_result(self, res, conf):
        spec_path = "temp_spec.png"
        if os.path.exists(spec_path):
            img = Image.open(spec_path)
            img = img.resize((900, 350), Image.Resampling.LANCZOS)
            self.current_img = ImageTk.PhotoImage(img)
            self.spec_label.config(image=self.current_img, text="")
        self.result_label.config(text=f"实时检测：{res} | 置信度：{conf:.2f}%")

    # ==================== UI更新 ====================
    def update_ui(self, res, conf, spec_path):
        if spec_path and os.path.exists(spec_path):
            img = Image.open(spec_path)
            img = img.resize((900, 350), Image.Resampling.LANCZOS)
            self.current_img = ImageTk.PhotoImage(img)
            self.spec_label.config(image=self.current_img, text="")
        else:
            self.spec_label.config(image="", text="声谱图显示失败")
        self.result_label.config(text=f"检测结果：{res} | 置信度：{conf:.2f}%")

if __name__ == "__main__":
    root = tk.Tk()
    app = UnderwaterDetectionApp(root)
    root.mainloop()
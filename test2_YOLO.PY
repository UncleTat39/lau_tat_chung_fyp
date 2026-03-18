from ultralytics import YOLO
import torch

# 1. 清理 PyTorch 显存缓存
torch.cuda.empty_cache()

# 2. 加载模型（不要立即 .to('cuda')）
model = YOLO("AI_model/yolo_people/best.pt")

# 3. 在推理时指定 device
results = model.predict(source=0, device=0, imgsz=320, half=True) 
# imgsz=320: 缩小尺寸能省大量内存
# half=True: 使用 FP16 半精度，内存占用减半

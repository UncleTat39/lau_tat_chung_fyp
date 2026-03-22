import cv2
import torch
from ultralytics import YOLO
import easyocr
import numpy as np

# 1. 初始化 YOLOv8 (使用 Nano 版本最省記憶體)
# .to('cuda').half() 可以將顯存佔用減少一半
yolo_model = YOLO("yolov8n.pt") 
yolo_model.to("cuda") # 先移到 GPU

# 2. 初始化 EasyOCR (僅載入英文，減少模型負擔)
reader = easyocr.Reader(['en'], gpu=True)

# 3. 開啟相機
cap = cv2.VideoCapture(0)

print("程序運行中，按 'q' 退出...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 【優化 A】縮小輸入解析度，減輕 GPU 壓力
    # 如果你的相機是 1080p，這行能救命
    display_frame = cv2.resize(frame, (640, 480))
    
    # 執行 YOLO 偵測
    # imgsz=320 進一步加速，conf=0.5 過濾雜訊
    results = yolo_model.predict(display_frame, imgsz=320, conf=0.5, half=True, verbose=False)
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # 獲取座標
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # 【優化 B】只裁切 (Crop) 目標區域進行 OCR
            # 這避免了對整張大圖做 OCR 導致的內存溢出
            roi = display_frame[y1:y2, x1:x2]

            if roi.size > 0:
                # 執行 OCR 辨識
                # detail=0 只返回文字，速度更快
                ocr_results = reader.readtext(roi, detail=0)
                
                if ocr_results:
                    text = ocr_results[0]
                    print(f"辨識結果: {text}")

                    # 畫框與文字
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display_frame, text, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 顯示畫面
    cv2.imshow("Jetson Orin Nano - YOLO + EasyOCR", display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 釋放資源
cap.release()
cv2.destroyAllWindows()
# 手動清理顯存
torch.cuda.empty_cache()

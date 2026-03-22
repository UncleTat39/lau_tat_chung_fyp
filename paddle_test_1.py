import cv2
import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR


# 1. 初始化模型
# 使用 YOLOv8 Nano 版本最省記憶體
yolo_model = YOLO("yolov8n.pt") 
# PaddleOCR 只在需要時初始化，lang='en' 或 'ch'
device = 'gpu' if torch.cuda.is_available() else 'cpu'

# 修改這行
ocr = PaddleOCR(use_textline_orientation=True, lang="en", device='cpu')


cap = cv2.VideoCapture(0) # 0 為 USB 相機

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 2. YOLO 偵測 (限制解析度為 640 以節省記憶體)
    results = yolo_model(frame, imgsz=640, conf=0.4)

    for r in results:
        for box in r.boxes:
            # 3. 獲取座標並裁切目標區域
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            roi = frame[y1:y2, x1:x2]

            if roi.size > 0:
                # 4. 僅對裁切出的小圖進行 OCR
                ocr_res = ocr.ocr(roi, cls=True)
                
                # 顯示結果
                for line in ocr_res:
                    if line:
                        text = line[0][1][0]
                        print(f"Detected Text: {text}")
                        cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Orin Nano YOLO+OCR", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

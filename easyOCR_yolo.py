import cv2
import time
import easyocr
from datetime import datetime
from ultralytics import YOLO

# 1. 初始化模型
# YOLO 模型 (確保 device='cuda')
model = YOLO("AI_model/yolo_people/best.pt").to('cuda')

# EasyOCR 閱讀器 (gpu=True 會自動調用 Jetson 的 CUDA)
# ['en', 'ch_sim'] 表示支持英文和簡體中文
reader = easyocr.Reader(['en', 'ch_sim'], gpu=True)

# 2. 打開攝像頭
cap = cv2.VideoCapture(0)
prev_time = 0

print("程序運行中，按 'q' 退出...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. YOLO 檢測 (僅過濾類別 0: person)
    results = model.predict(source=frame, device='cuda', verbose=False, classes=[0])
    person_count = len(results[0].boxes)
    annotated_frame = results[0].plot()

    # 4. EasyOCR 識別 (可選：每隔幾幀識別一次以節省資源)
    # 這裡示範對整幀進行 OCR，你也可以只剪切 YOLO 框出的區域進行 OCR
    ocr_results = reader.readtext(frame)
    
    # 在畫面上繪製 OCR 結果
    for (bbox, text, prob) in ocr_results:
        if prob > 0.5: # 僅顯示置信度大於 0.5 的文字
            (tl, tr, br, bl) = bbox
            cv2.putText(annotated_frame, text, (int(tl[0]), int(tl[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # 5. 計算 FPS 和 獲取時間
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 6. 疊加狀態信息
    info = f"FPS: {int(fps)} | People: {person_count} | {now}"
    cv2.putText(annotated_frame, info, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 7. 顯示
    cv2.imshow("Jetson Orin Nano - YOLO + EasyOCR", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

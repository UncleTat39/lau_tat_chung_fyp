import cv2
import time
import easyocr
from datetime import datetime

# 1. 初始化 EasyOCR
reader = easyocr.Reader(['en', 'ch_sim'], gpu=True)

# 2. 設定參數
cap = cv2.VideoCapture(0)
prev_time = 0
frame_count = 0
# 每隔多少幀進行一次 OCR 辨識 (例如 10 幀，約 0.3 秒更新一次文字)
SKIP_FRAMES = 5
ocr_results = [] # 儲存最後一次辨識結果

print("程序運行中，按 'q' 退出...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # 為了防止記憶體溢出，統一縮小畫面顯示與處理
    display_frame = cv2.resize(frame, (640, 480))

    # 3. 跳幀邏輯：只有在達到指定幀數時才跑 OCR
    if frame_count % SKIP_FRAMES == 0:
        # 直接對縮小後的圖進行 OCR，速度最快
        ocr_results = reader.readtext(display_frame)
        # 重置計數器避免數值過大
        if frame_count > 1000: frame_count = 0 

    # 4. 繪製最後一次的 OCR 結果 (即使當前幀沒在運算，也會顯示舊結果)
    for (bbox, text, prob) in ocr_results:
        if prob > 0.4:
            tl, tr, br, bl = bbox
            tl = (int(tl[0]), int(tl[1]))
            br = (int(br[0]), int(br[1]))
            
            # 畫框與文字
            cv2.rectangle(display_frame, tl, br, (0, 255, 0), 2)
            cv2.putText(display_frame, f"{text} ({prob:.2f})", (tl[0], tl[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # 5. 計算實時 FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    
    # 6. 狀態顯示
    status = f"FPS: {int(fps)} | OCR Interval: {SKIP_FRAMES}f | {datetime.now().strftime('%H:%M:%S')}"
    cv2.putText(display_frame, status, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Jetson Orin Nano - Optimized OCR", display_frame)
    print(ocr_results)  # 在控制台打印 OCR 結果
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

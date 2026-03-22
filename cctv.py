import cv2
import time
from datetime import datetime
from ultralytics import YOLO

# 1. 加载模型并推送到 GPU
model = YOLO("AI_model/yolo_people/best.pt").to('cuda')

# 2. 打开 USB 摄像头
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头")
    exit()

# 初始化 FPS 计算变量
prev_time = 0

print("按 'q' 键退出...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. 实时推理
    # classes=[0] 表示只检测 ID 为 0 的类别（通常是 person）
    results = model.predict(source=frame, device='cuda', stream=False, verbose=False, classes=[0])
    
    # 4. 获取检测到的人数
    person_count = len(results[0].boxes)

    # 5. 绘制检测框
    annotated_frame = results[0].plot()

    # --- 计算并显示 FPS ---
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # --- 获取当前时间 ---
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 6. 在画面上叠加信息 (文字背景/位置可根据需要调整)
    info_text = f"FPS: {int(fps)} | Count: {person_count} | {now}"
    cv2.putText(annotated_frame, info_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 7. 显示窗口
    cv2.imshow("Jetson Orin Nano - YOLO Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

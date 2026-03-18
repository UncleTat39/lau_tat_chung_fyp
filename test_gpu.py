import cv2
from ultralytics import YOLO

# 1. 加载模型并推送到 GPU
model = YOLO("AI_model/yolo_people/best.pt").to('cuda')

# 2. 打开 USB 摄像头
# 通常 0 是内置摄像头或第一个 USB 摄像头，1 是第二个
cap = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头，请检查连接或尝试更换索引 (0, 1, 2...)")
    exit()

print("按 'q' 键退出预览...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. 在 GPU 上进行实时推理
    # stream=True 模式在 Jetson 上更省内存
    results = model.predict(source=frame, device='cuda', stream=False, verbose=False)

    # 4. 绘制结果
    annotated_frame = results[0].plot()

    # 5. 显示窗口
    cv2.imshow("YOLOv8 Jetson Orin Nano - USB Cam", annotated_frame)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import time
import cv2
import numpy as np
import afb1
from tensorflow.keras.models import load_model
from ultralytics import YOLO

# -----------------------------
# 1. 모델 로드
# -----------------------------
cnn_model = load_model('CNN.h5')
class_names = ['go', 'left', 'right']

yolo_model = YOLO("best.pt")

# -----------------------------
# 2. 시스템 초기화
# -----------------------------
afb1.camera.init(640, 480, 15)
afb1.gpio.init()

prev_class = None
i = 0
prev_time = time.time()

# [설정] 언덕 진입을 고려해 기본 모터 출력을 75로 상향 (필요시 70~85 사이로 조절)
MOTOR_SPEED = 75  

# [설정] YOLO 연산 부하 감소용 프레임 스킵 설정 (3프레임당 1번 추론)
frame_count = 0
yolo_interval = 3
annotated_frame = None

try:
    while True:
        # 모터 출력 유지
        afb1.gpio.motor(MOTOR_SPEED)

        # -----------------------------
        # 프레임 획득 및 BGR 변환
        # -----------------------------
        frame = afb1.camera.get_image()
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        height, width, _ = frame_bgr.shape

        # -----------------------------
        # 3. CNN 조향 추론 (매 프레임 실행)
        # -----------------------------
        # ROI 설정 (하단 50% 영역)
        roi = frame_bgr[int(height * 0.5):, :]
        input_img = cv2.resize(roi, (64, 64))
        input_img = input_img.astype(np.float32) / 255.0
        input_img = np.expand_dims(input_img, axis=0)

        prediction = cnn_model.predict(input_img, verbose=0)
        pred_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction)

        # 조향 제어 (상태 변경 시에만 작동)
        if pred_class != prev_class:
            if pred_class == 'left':
                afb1.gpio.servo(30)
            elif pred_class == 'right':
                afb1.gpio.servo(150)
            elif pred_class == 'go':
                afb1.gpio.servo(80)
            prev_class = pred_class

        # -----------------------------
        # 4. YOLO 추론 (주기적 실행)
        # -----------------------------
        if frame_count % yolo_interval == 0:
            yolo_results = yolo_model(frame_bgr, imgsz=320, conf=0.25)
            annotated_frame = yolo_results[0].plot()
        else:
            if annotated_frame is None:
                annotated_frame = frame_bgr.copy()

        frame_count += 1

        # -----------------------------
        # 5. OSD 화면 표시 및 FPS 계산
        # -----------------------------
        display_frame = annotated_frame.copy()

        # CNN 제어 정보 출력
        label = f"CNN: {pred_class.upper()} ({confidence:.2f})"
        cv2.putText(display_frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ROI 박스 표시
        cv2.rectangle(display_frame, (0, int(height * 0.5)), (width, height), (255, 0, 0), 2)

        # FPS 표시
        now = time.time()
        fps = 1 / (now - prev_time)
        prev_time = now
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # -----------------------------
        # 6. Flask 스트리밍 전송 (RGB 변환)
        # -----------------------------
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        afb1.flask.imshow("AFB AutoDrive + YOLO", frame_rgb, 0)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    afb1.gpio.stop_all()
    afb1.camera.release_camera()
    cv2.destroyAllWindows()

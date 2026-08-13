# -*- coding: utf-8 -*-
"""
CNN + YOLO 통합 자율주행 코드

기준 원본
- CNN: L_6_CNN.py 코드 원본.txt
- YOLO: 3_obstacle_avoid.py

통합 원칙
1) 카메라는 afb1.camera 하나만 사용한다.
2) 한 프레임을 CNN과 YOLO가 같이 사용한다.
3) YOLO가 GO일 때만 CNN의 go/left/right 조향을 사용한다.
4) YOLO가 STOP / SPEED_UP / TURN_RIGHT / CHANGE_TO_LANE_* 를 내리면 YOLO를 우선한다.
5) CNN 전처리(하단 50%, 64x64, /255.0)와 조향각(30/80/150)은 원본 그대로 유지한다.

주의
- 원본 YOLO 코드에는 SPEED_UP / TURN_RIGHT / CHANGE_TO_LANE_* 를 실제 자동차가
  '몇 초 동안' 수행해야 하는지 정의되어 있지 않다.
- 아래 YOLO 제어부의 속도/서보 값은 실행 가능하도록 연결한 기본값이며,
  실제 트랙에서 조정해야 한다.
"""

import cv2
import time
import threading
import numpy as np
from pathlib import Path
from flask import Flask, Response
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import afb1


# =========================================================
# 0. 설정값
# =========================================================

# 통합 파일을 AI_CODE 루트에서 실행하는 경우를 우선 지원하고,
# 모델이 현재 폴더에 있는 경우도 자동으로 찾는다.
def find_model_path(candidates):
    for p in candidates:
        if Path(p).exists():
            return str(p)
    # 못 찾으면 첫 후보를 반환해서 load 단계에서 명확한 파일 오류가 나게 한다.
    return str(candidates[0])


CNN_MODEL_PATH = find_model_path([
    "2_lec/cnn_model_gen_noaug_2.h5",
    "cnn_model_gen_noaug_2.h5",
])

YOLO_MODEL_PATH = find_model_path([
    "3_lec/best.pt",
    "best.pt",
])

CNN_CLASS_NAMES = ["go", "left", "right"]
CONF_THRES = 0.5

FRAME_W = 640
FRAME_H = 480
FRAME_FPS = 15

# CNN 원본 주행값 그대로
NORMAL_SPEED = 60
SERVO_LEFT = 30
SERVO_GO = 80
SERVO_RIGHT = 150

# 아래 값들은 YOLO 원본에 실제 모터 제어값이 없어서 추가한 '트랙 조정값'
SPEED_UP_SPEED = 80
LANE_CHANGE_SPEED = 60
TURN_RIGHT_SPEED = 60

# YOLO 원본 설정값
CLASS_PERSON = "person"
CLASS_CAR = "car"
CLASS_TRAFFIC_LIGHT = "traffic_light"
CLASS_HILL_SIGN = "hill_sign"
CLASS_RIGHT_SIGN = "right_sign"

PERSON_STOP_HEIGHT_RATIO = 0.35
CAR_CHANGE_HEIGHT_RATIO = 0.30
SIGN_COOLDOWN_SEC = 5.0
MIN_COLOR_PIXELS = 15

# 웹 스트리밍
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000


# =========================================================
# 1. 신호등 색 판별 - YOLO 원본 그대로
# =========================================================

def get_traffic_light_color(box_img):
    if box_img is None or box_img.size == 0:
        return None

    hsv = cv2.cvtColor(box_img, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, lower_red1, upper_red1),
        cv2.inRange(hsv, lower_red2, upper_red2),
    )

    lower_yellow = np.array([15, 50, 50])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_green = np.array([30, 60, 60])
    upper_green = np.array([90, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    counts = {
        "RED": cv2.countNonZero(mask_red),
        "YELLOW": cv2.countNonZero(mask_yellow),
        "GREEN": cv2.countNonZero(mask_green),
    }

    best_color = max(counts, key=counts.get)

    if counts[best_color] < MIN_COLOR_PIXELS:
        return None

    return best_color


# =========================================================
# 2. YOLO 미션 컨트롤러 - 원본 로직 유지
# =========================================================

class MissionController:
    def __init__(self, start_lane=1):
        self.current_lane = start_lane
        self.last_sign_time = {
            CLASS_HILL_SIGN: 0.0,
            CLASS_RIGHT_SIGN: 0.0,
        }

    def decide(self, boxes, class_names, frame_w, frame_h, frame):
        dets = []

        for box in boxes:
            cls_id = int(box.cls[0])
            label = class_names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2
            height_ratio = (y2 - y1) / frame_h
            dets.append((label, x1, y1, x2, y2, cx, height_ratio))

        # 1순위: 사람 근접 -> STOP
        people = [d for d in dets if d[0] == CLASS_PERSON]
        if people:
            closest = max(people, key=lambda d: d[6])
            if closest[6] >= PERSON_STOP_HEIGHT_RATIO:
                return "STOP", "사람 근접"

        # 2순위: 빨간 신호등 -> STOP
        lights = [d for d in dets if d[0] == CLASS_TRAFFIC_LIGHT]
        if lights:
            light = max(lights, key=lambda d: d[6])
            x1, y1, x2, y2 = (int(v) for v in light[1:5])
            crop = frame[
                max(0, y1):max(0, y2),
                max(0, x1):max(0, x2),
            ]
            color = get_traffic_light_color(crop)
            if color == "RED":
                return "STOP", "신호등 빨강"

        # 3순위: 내 차선의 앞차 -> 반대 차선으로 변경
        cars = [d for d in dets if d[0] == CLASS_CAR]
        if cars:
            closest_car = max(cars, key=lambda d: d[6])
            cx = closest_car[5]
            car_lane = 1 if cx < frame_w / 2 else 2

            if (
                car_lane == self.current_lane
                and closest_car[6] >= CAR_CHANGE_HEIGHT_RATIO
            ):
                self.current_lane = 2 if self.current_lane == 1 else 1
                return (
                    f"CHANGE_TO_LANE_{self.current_lane}",
                    f"{car_lane}차선 앞차 근접",
                )

        # 4순위: 표지판 이벤트
        now = time.time()
        sign_events = [
            (CLASS_HILL_SIGN, "SPEED_UP"),
            (CLASS_RIGHT_SIGN, "TURN_RIGHT"),
        ]

        for cls_label, action_name in sign_events:
            seen = any(d[0] == cls_label for d in dets)
            if (
                seen
                and (now - self.last_sign_time[cls_label]) > SIGN_COOLDOWN_SEC
            ):
                self.last_sign_time[cls_label] = now
                return action_name, f"{cls_label} 표지판 인식"

        # 5순위: 특별한 사유 없음 -> CNN 사용
        return "GO", None


# =========================================================
# 3. CNN 전처리/예측 - 사용자 CNN 원본 그대로 함수화
# =========================================================

def cnn_predict(cnn_model, frame_bgr):
    height = frame_bgr.shape[0]

    # 원본: 화면 하단 50% ROI
    roi = frame_bgr[int(height * 0.5):, :]

    # 원본: 64x64 -> float32 -> 0~1 정규화 -> batch 차원
    input_img = cv2.resize(roi, (64, 64))
    input_img = input_img.astype(np.float32) / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    prediction = cnn_model.predict(input_img, verbose=0)
    pred_class = CNN_CLASS_NAMES[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return pred_class, confidence


# =========================================================
# 4. 실제 자동차 제어
# =========================================================

def apply_cnn_steering(pred_class):
    """CNN 원본의 서보 값 그대로."""
    if pred_class == "left":
        afb1.gpio.servo(SERVO_LEFT)
    elif pred_class == "right":
        afb1.gpio.servo(SERVO_RIGHT)
    elif pred_class == "go":
        afb1.gpio.servo(SERVO_GO)


def apply_final_command(action, pred_class, prev_cnn_class):
    """
    YOLO가 우선이고, action == GO일 때만 CNN을 적용한다.

    반환:
      (화면/로그에 표시할 final_command, 갱신된 prev_cnn_class)
    """

    # YOLO 1순위: 정지
    if action == "STOP":
        afb1.gpio.motor(0)
        # 다음에 다시 GO가 되면 CNN 조향을 반드시 재적용하도록 초기화
        return "STOP", None

    # YOLO: 속도 증가
    if action == "SPEED_UP":
        afb1.gpio.motor(SPEED_UP_SPEED)
        # 조향은 현재 CNN 판단을 사용
        apply_cnn_steering(pred_class)
        return "SPEED_UP", pred_class

    # YOLO: 우회전
    if action == "TURN_RIGHT":
        afb1.gpio.motor(TURN_RIGHT_SPEED)
        afb1.gpio.servo(SERVO_RIGHT)
        return "TURN_RIGHT", None

    # YOLO: 1차선으로 변경 = 왼쪽 방향
    if action == "CHANGE_TO_LANE_1":
        afb1.gpio.motor(LANE_CHANGE_SPEED)
        afb1.gpio.servo(SERVO_LEFT)
        return "CHANGE_TO_LANE_1", None

    # YOLO: 2차선으로 변경 = 오른쪽 방향
    if action == "CHANGE_TO_LANE_2":
        afb1.gpio.motor(LANE_CHANGE_SPEED)
        afb1.gpio.servo(SERVO_RIGHT)
        return "CHANGE_TO_LANE_2", None

    # YOLO가 GO -> CNN 원본 주행
    afb1.gpio.motor(NORMAL_SPEED)

    # CNN 원본처럼 조향값이 바뀔 때만 서보 명령
    if pred_class != prev_cnn_class:
        apply_cnn_steering(pred_class)
        prev_cnn_class = pred_class

    return pred_class.upper(), prev_cnn_class


# =========================================================
# 5. Flask 웹 스트리밍 - YOLO 원본 유지
# =========================================================

app = Flask(__name__)
latest_jpeg = None
frame_lock = threading.Lock()

HTML_PAGE = """
<html>
  <head><title>CNN + YOLO Mission Control</title></head>
  <body style="background:#111; text-align:center;">
    <h2 style="color:white;">CNN + YOLO 자율주행 카메라</h2>
    <img src="/video_feed" style="max-width:95%; border:2px solid white;">
  </body>
</html>
"""


@app.route("/")
def index():
    return HTML_PAGE


def mjpeg_generator():
    while True:
        with frame_lock:
            frame_bytes = latest_jpeg

        if frame_bytes is None:
            time.sleep(0.01)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(
        mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# =========================================================
# 6. CNN + YOLO 통합 루프
# =========================================================

def mission_loop():
    global latest_jpeg

    print(f"CNN model : {CNN_MODEL_PATH}")
    print(f"YOLO model: {YOLO_MODEL_PATH}")

    # 모델은 루프 밖에서 한 번만 로드
    cnn_model = load_model(CNN_MODEL_PATH, compile=False)
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_class_names = yolo_model.names

    print(f"YOLO classes: {yolo_class_names}")

    controller = MissionController(start_lane=1)

    # CNN 원본의 시스템 초기화 방식
    afb1.camera.init(FRAME_W, FRAME_H, FRAME_FPS)
    afb1.gpio.init()

    ACTION_COLOR = {
        "STOP": (0, 0, 255),
        "GO": (0, 255, 0),
        "SPEED_UP": (255, 255, 0),
        "TURN_RIGHT": (0, 255, 255),
        "CHANGE_TO_LANE_1": (0, 255, 255),
        "CHANGE_TO_LANE_2": (0, 255, 255),
    }

    prev_cnn_class = None
    i = 0

    try:
        while True:
            start_time = time.time()

            # -------------------------------------------------
            # 카메라는 딱 한 번 읽는다.
            # CNN 원본에서 afb1.camera.get_image()는 RGB 배열이므로
            # OpenCV/YOLO가 사용할 BGR로 변환한다.
            # -------------------------------------------------
            frame_rgb = afb1.camera.get_image()
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

            frame_h, frame_w = frame_bgr.shape[:2]

            # 1) CNN 차선 조향 판단
            pred_class, cnn_conf = cnn_predict(cnn_model, frame_bgr)

            # 2) YOLO 미션 판단
            results = yolo_model(
                frame_bgr,
                conf=CONF_THRES,
                verbose=False,
            )[0]

            action, reason = controller.decide(
                results.boxes,
                yolo_class_names,
                frame_w,
                frame_h,
                frame_bgr,
            )

            # 3) 최종 자동차 제어
            #    YOLO GO -> CNN 사용
            #    그 외 -> YOLO 우선
            final_command, prev_cnn_class = apply_final_command(
                action,
                pred_class,
                prev_cnn_class,
            )

            # 콘솔 출력
            print(
                f"[{i}] "
                f"CNN={pred_class.upper()} ({cnn_conf:.2f}) | "
                f"YOLO={action} | "
                f"FINAL={final_command} | "
                f"LANE={controller.current_lane}"
            )
            i += 1

            # -------------------------------------------------
            # 화면 표시: YOLO 박스 + CNN/YOLO/최종 명령
            # -------------------------------------------------
            annotated = results.plot()

            # CNN 원본의 ROI 경계 표시
            roi_y = int(frame_h * 0.5)
            cv2.rectangle(
                annotated,
                (0, roi_y),
                (frame_w - 1, frame_h - 1),
                (255, 0, 0),
                2,
            )

            color = ACTION_COLOR.get(action, (255, 255, 255))

            cv2.putText(
                annotated,
                f"CNN: {pred_class.upper()} ({cnn_conf:.2f})",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"YOLO ACTION: {action}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            cv2.putText(
                annotated,
                f"FINAL: {final_command}",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                annotated,
                f"LANE: {controller.current_lane}",
                (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            elapsed = time.time() - start_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0

            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (20, frame_h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            # 브라우저 스트리밍용 JPEG
            ok, buf = cv2.imencode(".jpg", annotated)
            if ok:
                with frame_lock:
                    latest_jpeg = buf.tobytes()

    except Exception as e:
        print(f"[ERROR] mission_loop: {e}")
        raise

    finally:
        afb1.gpio.stop_all()
        afb1.camera.release_camera()
        cv2.destroyAllWindows()


# =========================================================
# 7. 실행부
# =========================================================

if __name__ == "__main__":
    # CNN + YOLO + 자동차 제어는 백그라운드 스레드
    t = threading.Thread(target=mission_loop, daemon=True)
    t.start()

    print(
        f"브라우저에서 http://<라즈베리파이 IP>:{WEB_PORT} 로 접속하세요. "
        "(IP 확인: hostname -I)"
    )

    try:
        app.run(
            host=WEB_HOST,
            port=WEB_PORT,
            threaded=True,
            use_reloader=False,
        )
    finally:
        # Flask 종료 시에도 안전 정지 시도
        try:
            afb1.gpio.stop_all()
        except Exception:
            pass
        try:
            afb1.camera.release_camera()
        except Exception:
            pass

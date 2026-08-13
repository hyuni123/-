"""
CNN + YOLO 통합 자율주행 코드

기준 원본
- CNN: L_6_CNN.py 코드 원본.txt
- YOLO: 3_obstacle_avoid.py

통합 원칙
1) 카메라는 afb1.camera 하나만 사용한다.
2) 한 프레임을 CNN과 YOLO가 같이 사용한다.
3) YOLO가 특별한 상황을 감지하지 않았을 때만 CNN의 go/left/right 조향을 사용한다.
4) YOLO가 사람/빨간 신호/장애물을 감지하면 YOLO 쪽 판단을 우선한다.
5) 장애물은 상태 머신으로
   NORMAL -> AVOID_RIGHT -> PASS_OBSTACLE -> RETURN_LEFT -> STABILIZE -> NORMAL
   순서로 회피한 뒤 CNN 주행으로 복귀한다.
6) CNN 전처리(하단 50%, 64x64, /255.0)와 조향각(30/80/150)은 원본 그대로 유지한다.

주의
- 회피 시간과 회피용 서보 값은 카메라만으로 정확한 복귀 위치를 알 수 없는
  현재 구성에서 사용하는 '초기 트랙 조정값'이다.
- 실제 트랙에서 AVOID_RIGHT_SEC / PASS_OBSTACLE_SEC /
  RETURN_LEFT_SEC / STABILIZE_SEC 값을 반드시 조정해야 한다.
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
    "lec_1/cnn_model_gen_noaug_2.h5",
    "cnn_model_gen_noaug_2.h5",
])

YOLO_MODEL_PATH = find_model_path([
    "lec_1/best.pt",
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

# YOLO/회피 제어용 트랙 조정값
SPEED_UP_SPEED = 80
AVOID_SPEED = 55
TURN_RIGHT_SPEED = 60

# 장애물 회피 시퀀스 시간(초) - 실제 트랙에서 조정 필요
AVOID_RIGHT_SEC = 0.55
PASS_OBSTACLE_SEC = 0.45
RETURN_LEFT_SEC = 0.55
STABILIZE_SEC = 0.25

# 표지판 동작 지속시간(초) - 필요하면 트랙에 맞게 조정
SPEED_UP_SEC = 1.00
SIGN_TURN_RIGHT_SEC = 0.80

# YOLO 원본 설정값
CLASS_PERSON = "person"
CLASS_CAR = "car"
CLASS_TRAFFIC_LIGHT = "traffic_light"
CLASS_HILL_SIGN = "hill_sign"
CLASS_RIGHT_SIGN = "right_sign"

PERSON_STOP_HEIGHT_RATIO = 0.35
CAR_CHANGE_HEIGHT_RATIO = 0.30
CAR_CENTER_MIN_RATIO = 0.25
CAR_CENTER_MAX_RATIO = 0.75
SIGN_COOLDOWN_SEC = 5.0
MIN_COLOR_PIXELS = 15

# 웹 스트리밍
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000

# 안정성 우선 최적화: YOLO는 3프레임마다, 스트리밍은 2프레임마다
YOLO_EVERY_N_FRAMES = 3
STREAM_EVERY_N_FRAMES = 2
STREAM_JPEG_QUALITY = 70
LOG_EVERY_N_FRAMES = 5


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
# 2. YOLO 미션 컨트롤러
#    YOLO는 "무엇이 보이는지"와 "특별 상황인지"만 판단한다.
#    실제 회피 동작의 지속/복귀는 4번 DriveStateController가 담당한다.
# =========================================================

class MissionController:
    def __init__(self):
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

        # 1순위: 사람 근접 -> 즉시 STOP
        people = [d for d in dets if d[0] == CLASS_PERSON]
        if people:
            closest = max(people, key=lambda d: d[6])
            if closest[6] >= PERSON_STOP_HEIGHT_RATIO:
                return "STOP", "사람 근접"

        # 2순위: 빨간 신호등 -> 즉시 STOP
        lights = [d for d in dets if d[0] == CLASS_TRAFFIC_LIGHT]
        if lights:
            light = max(lights, key=lambda d: d[6])
            x1, y1, x2, y2 = (int(v) for v in light[1:5])
            crop = frame[
                max(0, y1):min(frame_h, max(0, y2)),
                max(0, x1):min(frame_w, max(0, x2)),
            ]
            color = get_traffic_light_color(crop)
            if color == "RED":
                return "STOP", "신호등 빨강"

        # 3순위: 주행 경로 전방의 차량/장애물 -> 회피 시퀀스 시작
        # 단순히 화면 좌/우 절반을 '차선'으로 간주하지 않고,
        # 중앙 주행 영역에 충분히 크게 잡힌 car만 장애물로 취급한다.
        cars = [d for d in dets if d[0] == CLASS_CAR]
        if cars:
            closest_car = max(cars, key=lambda d: d[6])
            cx_ratio = closest_car[5] / frame_w

            if (
                CAR_CENTER_MIN_RATIO <= cx_ratio <= CAR_CENTER_MAX_RATIO
                and closest_car[6] >= CAR_CHANGE_HEIGHT_RATIO
            ):
                return "OBSTACLE", "전방 차량/장애물 근접"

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

        # 특별한 사유 없음 -> CNN 사용
        return "GO", None


# =========================================================
# 3. CNN 전처리/예측 - 사용자 CNN 원본 그대로 함수화
# =========================================================

def cnn_predict(cnn_model, frame_rgb):
    # 안전장치: CNN 입력은 반드시 RGB 3채널
    if frame_rgb.ndim == 3 and frame_rgb.shape[2] == 4:
        frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGBA2RGB)

    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(
            f"CNN 입력은 3채널 RGB여야 합니다. 현재 shape={frame_rgb.shape}"
        )

    height = frame_rgb.shape[0]

    # CNN 단독 주행과 동일하게 RGB 원본의 하단 50% ROI 사용
    roi = frame_rgb[int(height * 0.5):, :]

    # 원본: 64x64 -> float32 -> 0~1 정규화 -> batch 차원
    input_img = cv2.resize(roi, (64, 64))
    input_img = input_img.astype(np.float32) / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    prediction = cnn_model.predict(input_img, verbose=0)
    pred_class = CNN_CLASS_NAMES[np.argmax(prediction)]
    confidence = float(np.max(prediction))

    return pred_class, confidence


# =========================================================
# 4. 실제 자동차 제어 + 상태 머신
# =========================================================

def apply_cnn_steering(pred_class):
    """CNN 원본의 서보 값 그대로."""
    if pred_class == "left":
        afb1.gpio.servo(SERVO_LEFT)
    elif pred_class == "right":
        afb1.gpio.servo(SERVO_RIGHT)
    elif pred_class == "go":
        afb1.gpio.servo(SERVO_GO)


class DriveStateController:
    """
    평상시에는 CNN 주행.
    YOLO가 OBSTACLE을 주면 아래 순서를 끝까지 수행한 뒤 CNN으로 복귀한다.

    NORMAL
      -> AVOID_RIGHT
      -> PASS_OBSTACLE
      -> RETURN_LEFT
      -> STABILIZE
      -> NORMAL

    STOP은 어느 상태에서든 최우선이며, 정지 중에는 상태 타이머도 멈춘다.
    """

    def __init__(self):
        self.state = "NORMAL"
        self.state_started_at = time.monotonic()
        self.stop_started_at = None
        self.speed_up_until = 0.0
        self.prev_cnn_class = None

    def _set_state(self, new_state, now):
        if self.state != new_state:
            print(f"[STATE] {self.state} -> {new_state}")
            self.state = new_state
            self.state_started_at = now
            self.prev_cnn_class = None

    def _pause_state_timer_for_stop(self, now):
        if self.stop_started_at is None:
            self.stop_started_at = now

    def _resume_state_timer_after_stop(self, now):
        if self.stop_started_at is not None:
            paused = now - self.stop_started_at
            self.state_started_at += paused
            self.speed_up_until += paused
            self.stop_started_at = None

    def apply(self, mission_action, pred_class):
        now = time.monotonic()

        # -------------------------------------------------
        # 0) 안전 정지는 모든 상태보다 우선
        # -------------------------------------------------
        if mission_action == "STOP":
            self._pause_state_timer_for_stop(now)
            afb1.gpio.motor(0)
            return "STOP", self.state

        self._resume_state_timer_after_stop(now)

        # -------------------------------------------------
        # 1) NORMAL 상태에서만 새 미션 시작
        #    회피 중에는 YOLO에서 장애물이 잠깐 사라져도
        #    정해진 회피 시퀀스를 끝까지 수행한다.
        # -------------------------------------------------
        if self.state == "NORMAL":
            if mission_action == "OBSTACLE":
                self._set_state("AVOID_RIGHT", now)

            elif mission_action == "TURN_RIGHT":
                self._set_state("SIGN_TURN_RIGHT", now)

            elif mission_action == "SPEED_UP":
                self.speed_up_until = now + SPEED_UP_SEC

        # -------------------------------------------------
        # 2) 장애물 회피 시퀀스
        # -------------------------------------------------
        elapsed = now - self.state_started_at

        if self.state == "AVOID_RIGHT":
            afb1.gpio.motor(AVOID_SPEED)
            afb1.gpio.servo(SERVO_RIGHT)

            if elapsed >= AVOID_RIGHT_SEC:
                self._set_state("PASS_OBSTACLE", now)

            return "AVOID_RIGHT", self.state

        if self.state == "PASS_OBSTACLE":
            afb1.gpio.motor(AVOID_SPEED)
            afb1.gpio.servo(SERVO_GO)

            if elapsed >= PASS_OBSTACLE_SEC:
                self._set_state("RETURN_LEFT", now)

            return "PASS_OBSTACLE", self.state

        if self.state == "RETURN_LEFT":
            afb1.gpio.motor(AVOID_SPEED)
            afb1.gpio.servo(SERVO_LEFT)

            if elapsed >= RETURN_LEFT_SEC:
                self._set_state("STABILIZE", now)

            return "RETURN_LEFT", self.state

        if self.state == "STABILIZE":
            afb1.gpio.motor(NORMAL_SPEED)
            afb1.gpio.servo(SERVO_GO)

            if elapsed >= STABILIZE_SEC:
                self._set_state("NORMAL", now)

            return "STABILIZE", self.state

        # -------------------------------------------------
        # 3) 우회전 표지판
        #    원본처럼 한 프레임만 우회전하지 않고 일정 시간 유지
        # -------------------------------------------------
        if self.state == "SIGN_TURN_RIGHT":
            afb1.gpio.motor(TURN_RIGHT_SPEED)
            afb1.gpio.servo(SERVO_RIGHT)

            if elapsed >= SIGN_TURN_RIGHT_SEC:
                self._set_state("NORMAL", now)

            return "SIGN_TURN_RIGHT", self.state

        # -------------------------------------------------
        # 4) NORMAL -> CNN 주행
        # -------------------------------------------------
        speed = SPEED_UP_SPEED if now < self.speed_up_until else NORMAL_SPEED
        afb1.gpio.motor(speed)

        if pred_class != self.prev_cnn_class:
            apply_cnn_steering(pred_class)
            self.prev_cnn_class = pred_class

        if speed == SPEED_UP_SPEED:
            return f"SPEED_UP+CNN_{pred_class.upper()}", self.state

        return f"CNN_{pred_class.upper()}", self.state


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

def _extract_detections(results, class_names):
    """YOLO 결과를 가벼운 박스 정보로 캐시한다."""
    dets = []
    if results is None:
        return dets
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = class_names[cls_id]
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append((int(x1), int(y1), int(x2), int(y2), label, conf))
    return dets


def _draw_detections(frame_bgr, detections):
    for x1, y1, x2, y2, label, conf in detections:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            frame_bgr,
            f"{label} {conf:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )


def mission_loop():
    """
    실행 안정성 우선 버전.
    - TensorFlow/CNN, YOLO, 카메라, GPIO는 모두 메인 주행 스레드에서 실행한다.
    - 별도의 YOLO worker 스레드를 만들지 않는다.
    - CNN은 매 프레임 RGB 원본으로 추론한다.
    - YOLO는 YOLO_EVERY_N_FRAMES마다 한 번만 추론한다.
    """
    global latest_jpeg

    print(f"CNN model : {CNN_MODEL_PATH}")
    print(f"YOLO model: {YOLO_MODEL_PATH}")

    # 모델/하드웨어 초기화는 같은 스레드에서 수행
    cnn_model = load_model(CNN_MODEL_PATH, compile=False)
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_class_names = yolo_model.names
    print(f"YOLO classes: {yolo_class_names}")

    mission_controller = MissionController()
    drive_controller = DriveStateController()

    afb1.camera.init(FRAME_W, FRAME_H, FRAME_FPS)
    afb1.gpio.init()

    ACTION_COLOR = {
        "STOP": (0, 0, 255),
        "GO": (0, 255, 0),
        "SPEED_UP": (255, 255, 0),
        "TURN_RIGHT": (0, 255, 255),
        "OBSTACLE": (0, 165, 255),
    }

    frame_index = 0
    last_yolo_action = "GO"
    last_yolo_reason = None
    cached_detections = []
    stop_latched = False

    try:
        while True:
            loop_started = time.perf_counter()

            # 1) 카메라는 한 번만 읽음
            frame_raw = afb1.camera.get_image()
            if frame_raw is None:
                print("[WARN] camera.get_image() returned None")
                continue

            # afb1 카메라가 RGBA(4채널)를 반환하는 환경 대응
            # CNN 모델은 RGB 3채널 입력을 기대하므로 Alpha 채널 제거
            if frame_raw.ndim == 3 and frame_raw.shape[2] == 4:
                frame_rgb = cv2.cvtColor(frame_raw, cv2.COLOR_RGBA2RGB)
            elif frame_raw.ndim == 3 and frame_raw.shape[2] == 3:
                frame_rgb = frame_raw
            else:
                raise ValueError(
                    f"지원하지 않는 카메라 프레임 형식: shape={frame_raw.shape}"
                )

            # CNN은 RGB, YOLO/OpenCV는 BGR
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            frame_h, frame_w = frame_bgr.shape[:2]

            # 2) CNN은 매 프레임 수행 -> 기존 주행 반응성 유지
            pred_class, cnn_conf = cnn_predict(cnn_model, frame_rgb)

            # 3) YOLO는 일정 프레임마다만 수행
            #    YOLO가 실행되는 프레임만 잠깐 느려질 수 있지만,
            #    별도 PyTorch/TensorFlow 스레드 충돌 가능성을 피한다.
            new_yolo_event = False
            if frame_index % YOLO_EVERY_N_FRAMES == 0:
                results = yolo_model(
                    frame_bgr,
                    conf=CONF_THRES,
                    verbose=False,
                )[0]

                last_yolo_action, last_yolo_reason = mission_controller.decide(
                    results.boxes,
                    yolo_class_names,
                    frame_w,
                    frame_h,
                    frame_bgr,
                )
                cached_detections = _extract_detections(results, yolo_class_names)
                new_yolo_event = True

                # STOP만 다음 YOLO 확인까지 유지
                if last_yolo_action == "STOP":
                    stop_latched = True
                else:
                    stop_latched = False

            # 4) 제어 명령 결정
            # STOP은 유지. 장애물/표지판 이벤트는 새 YOLO 결과가 나온 순간만 전달.
            # 회피/우회전/속도증가의 지속시간은 DriveStateController가 책임진다.
            if stop_latched:
                control_action = "STOP"
            elif new_yolo_event:
                control_action = last_yolo_action
            else:
                control_action = "GO"

            final_command, drive_state = drive_controller.apply(
                control_action,
                pred_class,
            )

            loop_elapsed = time.perf_counter() - loop_started
            loop_fps = 1.0 / loop_elapsed if loop_elapsed > 0 else 0.0

            if frame_index % LOG_EVERY_N_FRAMES == 0:
                print(
                    f"[{frame_index}] "
                    f"CNN={pred_class.upper()} ({cnn_conf:.2f}) | "
                    f"YOLO={last_yolo_action} | "
                    f"CTRL={control_action} | "
                    f"FINAL={final_command} | "
                    f"STATE={drive_state} | "
                    f"FPS={loop_fps:.1f}"
                )

            # 5) 스트리밍은 일부 프레임만 JPEG 인코딩
            if frame_index % STREAM_EVERY_N_FRAMES == 0:
                annotated = frame_bgr.copy()
                _draw_detections(annotated, cached_detections)

                roi_y = int(frame_h * 0.5)
                cv2.rectangle(
                    annotated,
                    (0, roi_y),
                    (frame_w - 1, frame_h - 1),
                    (255, 0, 0),
                    2,
                )

                color = ACTION_COLOR.get(last_yolo_action, (255, 255, 255))
                cv2.putText(
                    annotated,
                    f"CNN: {pred_class.upper()} ({cnn_conf:.2f})",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2,
                )
                cv2.putText(
                    annotated,
                    f"YOLO: {last_yolo_action}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2,
                )
                cv2.putText(
                    annotated,
                    f"FINAL: {final_command}",
                    (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2,
                )
                cv2.putText(
                    annotated,
                    f"STATE: {drive_state}",
                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2,
                )
                cv2.putText(
                    annotated,
                    f"FPS: {loop_fps:.1f}",
                    (20, frame_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2,
                )

                ok, buf = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY],
                )
                if ok:
                    with frame_lock:
                        latest_jpeg = buf.tobytes()

            frame_index += 1

    except KeyboardInterrupt:
        print("\n[INFO] 사용자 종료")
    except Exception as e:
        print(f"[ERROR] mission_loop: {type(e).__name__}: {e}")
        raise
    finally:
        try:
            afb1.gpio.stop_all()
        except Exception:
            pass
        try:
            afb1.camera.release_camera()
        except Exception:
            pass
        cv2.destroyAllWindows()


# =========================================================
# 7. 실행부
# =========================================================

def run_web_server():
    app.run(
        host=WEB_HOST,
        port=WEB_PORT,
        threaded=True,
        use_reloader=False,
    )


if __name__ == "__main__":
    # Flask만 보조 스레드에서 실행.
    # TensorFlow / YOLO / 카메라 / GPIO 주행 루프는 메인 스레드에서 실행한다.
    web_thread = threading.Thread(target=run_web_server, daemon=True)
    web_thread.start()

    print(
        f"브라우저에서 http://<라즈베리파이 IP>:{WEB_PORT} 로 접속하세요. "
        "(IP 확인: hostname -I)"
    )

    mission_loop()

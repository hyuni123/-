# -*- coding: utf-8 -*-
"""
3_obstacle_avoid.py

[이 파일이 하는 일]
YOLO가 카메라 영상에서 아래 5가지를 인식하고, 그 결과로 주행 행동을 하나 결정한다.
카메라는 노트북 웹캠이 아니라 "자동차에 달린 라즈베리파이 카메라 모듈(CSI 케이블)"을 사용한다.

  1) 언덕 표지판    -> SPEED_UP   (속도를 올려야 함)
  2) T자 우회전 표지판 -> TURN_RIGHT (우회전)
  3) 사람          -> STOP       (속도 줄이다가 멈춤)
  4) 앞차 2대       -> CHANGE_TO_LANE_2 / CHANGE_TO_LANE_1
                       (1차선 앞차 보면 2차선으로, 거기서 또 2차선 앞차 보면 1차선으로)
  5) 신호등         -> STOP(빨강) / GO(초록)

[전체 시스템에서의 위치]
- 차선 자체를 따라가는 조향(직진/좌/우)  = CNN 담당 (2_lec/4_lane_cnn.py)
- "무엇을 봤을 때 무엇을 할지"의 미션 판단 = 이 파일(YOLO) 담당
매 프레임마다 YOLO 판단이 CNN 조향값보다 우선순위가 높다고 보고,
YOLO가 GO를 내놓을 때만 CNN이 계산한 조향값을 그대로 쓰면 된다. (파일 맨 아래 통합 예시)

[중요 - 팀원과 꼭 맞춰야 하는 것]
아래 CLASS_* 값들은 roboflow에서 라벨링할 때 실제로 붙인 클래스 이름과
"정확히 똑같은 철자"여야 코드가 동작한다. 지금 학습된 best.pt에는 person/car만
있으므로, 신호등/언덕표지판/우회전표지판 3개는 roboflow에 새로 라벨링 후
재학습해서 best.pt를 교체해야 이 코드가 실제로 그 3개를 인식할 수 있다.
(재학습 방법은 yolo.py 참고 / 아래 train_yolo.py 참고)

[라즈베리파이 카메라 모듈 사용 시 꼭 필요한 준비]
picamera2 라이브러리가 있어야 한다. 라즈베리파이 OS(Bullseye 이상)에는 보통
시스템 파이썬에 이미 깔려있는데, 우리처럼 venv(가상환경)를 쓰는 경우에는
venv가 그 시스템 패키지를 못 보는 경우가 많다. 아래처럼 "시스템 패키지를 보게"
venv를 만들어야 picamera2를 따로 pip install 안 하고 바로 쓸 수 있다.
    python3 -m venv --system-site-packages venv
(이미 만든 venv라면 안에 있는 pyvenv.cfg 파일에서 include-system-site-packages = true 로 수정)

[화면 보는 방법 - MobaXterm(SSH)로 접속해서 쓸 때]
라즈베리파이는 모니터가 없는(headless) 상태로 MobaXterm에서 SSH로만 접속하기 때문에,
cv2.imshow()로 창을 띄우는 방식은 애초에 화면이 뜰 곳이 없어서 동작하지 않는다.
그래서 이 코드는 라즈베리파이 안에 작은 웹서버(Flask)를 하나 띄우고,
같은 와이파이에 연결된 노트북/폰 브라우저에서 라즈베리파이의 IP 주소로 접속하면
실시간 화면(박스+ACTION 표시)을 볼 수 있게 만들었다.

  1) MobaXterm으로 라즈베리파이에 SSH 접속
  2) 터미널에서 라즈베리파이 IP 확인:  hostname -I
  3) AI_CODE 폴더에서 실행:  python 3_lec/3_obstacle_avoid.py
  4) 같은 와이파이에 있는 아무 기기 브라우저에서 아래 주소로 접속
       http://<2번에서 확인한 IP>:5000
     예) http://192.168.0.23:5000
"""

import cv2
import time
import threading
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO


### 0단계 : 설정값 (팀 상황에 맞게 여기만 조절하면 됨) ###
MODEL_PATH = "3_lec/best.pt"
CONF_THRES = 0.5

# 카메라 종류 선택
#   "picamera" : 자동차에 달린 라즈베리파이 카메라 모듈(CSI) - 실제 주행용
#   "usb"      : 일반 USB 웹캠 - 노트북에서 코드만 테스트해볼 때 편하게 쓰려고 남겨둠
CAMERA_SOURCE = "picamera"
CAM_INDEX = 0          # CAMERA_SOURCE == "usb"일 때만 사용
FRAME_SIZE = (640, 480)  # (가로, 세로)

# 웹으로 화면 보기 설정 - 브라우저에서 http://<라즈베리파이IP>:WEB_PORT 로 접속
WEB_HOST = "0.0.0.0"   # 0.0.0.0 = 같은 와이파이 안 다른 기기에서도 접속 가능하게 전체 개방
WEB_PORT = 5000

# roboflow 라벨 이름과 반드시 동일해야 함 (대소문자까지)
CLASS_PERSON = "person"
CLASS_CAR = "car"
CLASS_TRAFFIC_LIGHT = "traffic_light"
CLASS_HILL_SIGN = "hill_sign"          # 언덕 표지판
CLASS_RIGHT_SIGN = "right_sign"        # T자 우회전 표지판

# 박스 높이가 화면 높이 대비 이 비율보다 크면 "가깝다"고 판단
PERSON_STOP_HEIGHT_RATIO = 0.35   # 사람: 이 정도 크기면 정지
CAR_CHANGE_HEIGHT_RATIO = 0.30    # 차: 이 정도 크기면 차선 변경

# 표지판은 한 번 인식하면 이 시간(초) 동안 같은 표지판으로 또 반응하지 않음 (중복 발동 방지)
SIGN_COOLDOWN_SEC = 5.0

# 색 판별용 최소 픽셀 수 (이보다 적게 검출되면 "색 불확실"로 보고 무시)
MIN_COLOR_PIXELS = 15


### 0-1단계 : 카메라 열기/읽기/닫기 함수 ###
# picamera2와 cv2.VideoCapture는 사용법이 서로 달라서, 아래 3개 함수 뒤로 숨겨두고
# 실행부(3단계)에서는 어떤 카메라를 쓰든 똑같은 방식으로 부를 수 있게 만든다.
def init_camera():
    if CAMERA_SOURCE == "picamera":
        from picamera2 import Picamera2
        picam2 = Picamera2()
        config = picam2.create_preview_configuration(
            main={"format": "RGB888", "size": FRAME_SIZE}
        )
        # 참고: picamera2에서 "RGB888"로 설정해도 실제 배열은 OpenCV가 쓰는 BGR 순서로 나온다.
        # (picamera2 공식 매뉴얼에 나오는 알려진 특이사항) -> 그래서 별도 색 변환 없이 바로 써도 됨.
        # 만약 화면에서 색이 반대로 보이면(예: 초록 신호등이 빨강으로 잡힘) 아래 두 줄 중
        # "BGR888"로 바꿔서 테스트해볼 것.
        picam2.configure(config)
        picam2.start()
        return picam2
    else:  # "usb"
        cap = cv2.VideoCapture(CAM_INDEX)
        if not cap.isOpened():
            print("카메라를 열 수 없습니다.")
            exit()
        return cap


def read_frame(camera):
    if CAMERA_SOURCE == "picamera":
        frame = camera.capture_array()   # 실패하면 예외를 던지므로 ret은 항상 True로 취급
        return True, frame
    else:
        return camera.read()


def release_camera(camera):
    if CAMERA_SOURCE == "picamera":
        camera.stop()
    else:
        camera.release()


### 1단계 : 신호등 색 판별 함수 ###
# OpenCV_CODE/4_lec/4_traffic_detect_cam.py 에서 쓰던 빨강/노랑/초록 HSV 범위를 그대로 사용.
# 차이점: 거기서는 화면 전체에서 신호등을 "색으로" 찾았지만,
#        여기서는 YOLO가 이미 신호등 위치(박스)를 찾아줬으니 그 박스 안에서만 색을 판단하면 됨.
def get_traffic_light_color(box_img):
    if box_img is None or box_img.size == 0:
        return None

    hsv = cv2.cvtColor(box_img, cv2.COLOR_BGR2HSV)

    lower_red1, upper_red1 = np.array([0, 120, 70]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([170, 120, 70]), np.array([180, 255, 255])
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1),
                               cv2.inRange(hsv, lower_red2, upper_red2))

    lower_yellow, upper_yellow = np.array([15, 50, 50]), np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_green, upper_green = np.array([30, 60, 60]), np.array([90, 255, 255])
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


### 2단계 : 미션 컨트롤러 ###
# 차선 상태(지금 몇 차선인지)나 표지판 중복방지처럼 "이전 프레임을 기억해야 하는" 판단은
# 클래스에 상태(state)로 저장해서 처리한다.
class MissionController:
    def __init__(self, start_lane=1):
        self.current_lane = start_lane   # 처음 출발 차선 (트랙 상황에 맞게 조절)
        self.last_sign_time = {CLASS_HILL_SIGN: 0.0, CLASS_RIGHT_SIGN: 0.0}

    def decide(self, boxes, class_names, frame_w, frame_h, frame):
        """
        한 프레임의 YOLO 검출 결과를 보고 최종 행동을 하나 결정해서 반환한다.
        반환값: (action: str, reason: str|None)

        우선순위 (위에서부터 먼저 검사, 먼저 걸리는 것이 최종 행동이 됨)
          1. 사람이 가까이 있다               -> STOP
          2. 신호등이 빨간불이다               -> STOP
          3. 내 차선 앞에 차가 가까이 있다      -> 반대 차선으로 CHANGE
          4. 우회전/언덕 표지판을 새로 봤다      -> TURN_RIGHT / SPEED_UP
          5. (해당 없음)                     -> GO  (CNN 조향값 그대로 사용)
        """
        # 프레임에서 관심있는 클래스만 정리 (label, x1,y1,x2,y2, cx, height_ratio)
        dets = []
        for box in boxes:
            cls_id = int(box.cls[0])
            label = class_names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = (x1 + x2) / 2
            height_ratio = (y2 - y1) / frame_h
            dets.append((label, x1, y1, x2, y2, cx, height_ratio))

        ### 1순위 : 사람 근접 -> 정지 ###
        people = [d for d in dets if d[0] == CLASS_PERSON]
        if people:
            closest = max(people, key=lambda d: d[6])
            if closest[6] >= PERSON_STOP_HEIGHT_RATIO:
                return "STOP", "사람 근접"

        ### 2순위 : 신호등 빨간불 -> 정지 ###
        lights = [d for d in dets if d[0] == CLASS_TRAFFIC_LIGHT]
        if lights:
            light = max(lights, key=lambda d: d[6])   # 가장 크게(가깝게) 보이는 신호등
            x1, y1, x2, y2 = (int(v) for v in light[1:5])
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            color = get_traffic_light_color(crop)
            if color == "RED":
                return "STOP", "신호등 빨강"
            # 초록/노랑/불확실이면 여기서 강제로 GO 하지 않고 아래 로직(차 회피 등)으로 계속 진행
            # -> 밑에서 다른 정지 사유가 없으면 결국 5순위에서 자연스럽게 GO가 됨

        ### 3순위 : 내 차선 앞의 차 -> 반대 차선으로 회피 ###
        cars = [d for d in dets if d[0] == CLASS_CAR]
        if cars:
            closest_car = max(cars, key=lambda d: d[6])
            cx = closest_car[5]
            car_lane = 1 if cx < frame_w / 2 else 2   # 화면 중앙 기준 왼쪽=1차선, 오른쪽=2차선
            if car_lane == self.current_lane and closest_car[6] >= CAR_CHANGE_HEIGHT_RATIO:
                self.current_lane = 2 if self.current_lane == 1 else 1
                return f"CHANGE_TO_LANE_{self.current_lane}", f"{car_lane}차선 앞차 근접"

        ### 4순위 : 표지판 이벤트 (쿨다운 동안 중복 발동 방지) ###
        now = time.time()
        sign_events = [(CLASS_HILL_SIGN, "SPEED_UP"), (CLASS_RIGHT_SIGN, "TURN_RIGHT")]
        for cls_label, action_name in sign_events:
            seen = any(d[0] == cls_label for d in dets)
            if seen and (now - self.last_sign_time[cls_label]) > SIGN_COOLDOWN_SEC:
                self.last_sign_time[cls_label] = now
                return action_name, f"{cls_label} 표지판 인식"

        ### 5순위 : 특별한 사유 없음 -> 기본 주행 ###
        return "GO", None


### 3단계 : 웹으로 화면 내보내기 (Flask) ###
# cv2.imshow 창 대신, 매 프레임을 jpg로 압축해서 이 변수에 저장해두고
# 브라우저가 /video_feed 로 요청할 때마다 최신 프레임을 계속 흘려보내는 방식(MJPEG 스트리밍).
app = Flask(__name__)
latest_jpeg = None
frame_lock = threading.Lock()   # 카메라 스레드와 웹서버 스레드가 동시에 같은 변수를 건드리지 않게 보호

HTML_PAGE = """
<html>
  <head><title>Mission Control</title></head>
  <body style="background:#111; text-align:center;">
    <h2 style="color:white;">자율주행 카메라 화면</h2>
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
            if latest_jpeg is None:
                continue
            frame_bytes = latest_jpeg
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(),
                     mimetype="multipart/x-mixed-replace; boundary=frame")


### 4단계 : 카메라+YOLO 미션 판단 루프 (백그라운드 스레드에서 계속 돌아감) ###
def mission_loop():
    global latest_jpeg

    model = YOLO(MODEL_PATH)
    class_names = model.names
    controller = MissionController(start_lane=1)
    cam = init_camera()

    ACTION_COLOR = {
        "STOP": (0, 0, 255),
        "GO": (0, 255, 0),
        "SPEED_UP": (255, 255, 0),
        "TURN_RIGHT": (0, 255, 255),
        "CHANGE_TO_LANE_1": (0, 255, 255),
        "CHANGE_TO_LANE_2": (0, 255, 255),
    }

    while True:
        start_time = time.time()

        ret, frame = read_frame(cam)
        if not ret:
            print("Failed to grab frame")
            break

        frame_h, frame_w = frame.shape[:2]

        # YOLO 추론
        results = model(frame, conf=CONF_THRES, verbose=False)[0]

        # 미션 판단
        action, reason = controller.decide(results.boxes, class_names, frame_w, frame_h, frame)

        # 시각화
        annotated = results.plot()
        color = ACTION_COLOR.get(action, (255, 255, 255))
        cv2.putText(annotated, f"ACTION: {action}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        cv2.putText(annotated, f"LANE: {controller.current_lane}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if reason:
            cv2.putText(annotated, reason, (20, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        fps = 1 / (time.time() - start_time)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (20, frame_h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 브라우저로 보낼 jpg로 압축해서 공유 변수에 저장
        ok, buf = cv2.imencode(".jpg", annotated)
        if ok:
            with frame_lock:
                latest_jpeg = buf.tobytes()

        # TODO(통합 시): action 값을 시리얼/모터 제어 쪽으로 보내면 됨
        # 예) send_to_car(action)


### 5단계 : 실행부 ###
if __name__ == "__main__":
    # 카메라+YOLO는 백그라운드 스레드에서 계속 돌리고,
    # 메인 스레드는 Flask 웹서버를 돌려서 브라우저 요청에 응답한다.
    t = threading.Thread(target=mission_loop, daemon=True)
    t.start()

    print(f"브라우저에서 http://<라즈베리파이 IP>:{WEB_PORT} 로 접속하세요. (IP 확인: hostname -I)")
    app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)


"""
[CNN + YOLO 통합 예시 - 참고용, 실제 실행 코드 아님]

from tensorflow.keras.models import load_model
cnn_model = load_model('2_lec/cnn_model_gen_noaug.h5')
lane_classes = ['go', 'left', 'right']
yolo_model = YOLO('3_lec/best.pt')
controller = MissionController(start_lane=1)

while True:
    ret, frame = cap.read()

    # 1) CNN: 차선 기준 조향 판단
    lane_input = preprocess_for_cnn(frame)          # 4_lane_cnn.py의 ROI+리사이즈+정규화 과정
    pred = cnn_model.predict(lane_input, verbose=0)
    steer = lane_classes[np.argmax(pred)]           # 'go' / 'left' / 'right'

    # 2) YOLO: 미션 판단 (사람/차/신호등/표지판)
    results = yolo_model(frame, conf=CONF_THRES, verbose=False)[0]
    action, reason = controller.decide(results.boxes, yolo_model.names,
                                        frame.shape[1], frame.shape[0], frame)

    # 3) 최종 명령 = YOLO 판단이 우선, 특별한 사유 없을 때만 CNN 조향값 사용
    final_command = steer if action == "GO" else action

    # send_to_car(final_command)
"""

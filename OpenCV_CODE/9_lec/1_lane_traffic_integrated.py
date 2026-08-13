"""
====================================================================
 차선 인식 + 신호등 인식 통합 자율주행 코드 (라즈베리파이용)
====================================================================
 - 차선 인식/조향값 계산 로직: 8_lec/2_lane_final.py 기반
 - 신호등 색상 인식 로직     : 4_lec/4_traffic_detect_cam.py 기반
 - 카메라 입력               : 라즈베리파이 카메라 모듈(picamera2) 우선,
                               없으면 USB 웹캠(cv2.VideoCapture)으로 자동 대체

 이 파일은 "인식 + 주행 판단(조향값/속도)"까지 담당하고, 서보/모터
 제어까지 연결되어 있습니다 (send_to_motor() / MotorController 참고).
====================================================================
"""

import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

# =====================================================================
# 0. 실행 설정
# =====================================================================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# 모니터/HDMI를 라즈베리파이에 직접 연결해서 cv2.imshow 창으로 볼 때만 True.
# SSH로만 접속하는 헤드리스 환경(디스플레이 없음)에서는 반드시 False로
# 두세요 — imshow가 열 디스플레이가 없어서 에러가 납니다.
DEBUG_VIEW = False

# 모니터 없이도 노트북 브라우저로 디버그 화면을 보고 싶을 때 True.
# 라즈베리파이에서 실행 후, 노트북 브라우저에서
#   http://<라즈베리파이 IP>:8000
# 로 접속하면 실시간 영상이 보입니다. (SSH 연결과 같은 네트워크 그대로 사용)
WEB_STREAM = True
WEB_STREAM_PORT = 8000

# 라즈베리파이 성능이 부족하면 매 프레임 대신 N프레임마다 한 번씩만
# 인식을 수행하도록 건너뛸 수 있습니다. (1이면 매 프레임 처리)
PROCESS_EVERY_N_FRAMES = 1

# PC에 카메라가 여러 개(노트북 내장캠 + 자동차 카메라 USB연결 등) 잡힐 때
# 어떤 걸 쓸지 지정하는 인덱스. 0=보통 내장캠인 경우가 많음.
# 어떤 번호가 자동차 카메라인지 모르면 9_lec/0_find_camera_index.py 로 확인하세요.
# (picamera2가 있는 라즈베리파이에서는 이 값이 무시되고 Pi 카메라 모듈이 우선됩니다.)
CAMERA_INDEX = 1

# 시각화(오버레이/마스크 등) 이미지를 만들지 여부.
# DEBUG_VIEW나 WEB_STREAM 둘 중 하나라도 켜져 있으면 만들어야 함.
VISUALIZE = DEBUG_VIEW or WEB_STREAM


# =====================================================================
# 1. 카메라 열기 (Pi 카메라 모듈 or USB 웹캠 자동 선택)
# =====================================================================
def open_camera(width=FRAME_WIDTH, height=FRAME_HEIGHT):
    """
    라즈베리파이 카메라 모듈(picamera2)이 설치되어 있으면 그것을 사용하고,
    없으면(또는 실패하면) 일반 USB 웹캠(cv2.VideoCapture)으로 자동 전환합니다.
    두 경우 모두 .read() -> (ret, frame_bgr) 형태로 동일하게 쓸 수 있게
    래퍼로 감싸서 반환합니다.
    """
    try:
        from picamera2 import Picamera2

        picam2 = Picamera2()
        config = picam2.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        picam2.configure(config)
        picam2.start()
        time.sleep(1.0)  # 센서/노출 안정화 대기

        class PicameraWrapper:
            def isOpened(self):
                return True

            def read(self):
                frame_rgb = picam2.capture_array()
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                return True, frame_bgr

            def release(self):
                picam2.stop()

        print("[INFO] picamera2로 라즈베리파이 카메라 모듈을 사용합니다.")
        return PicameraWrapper()

    except Exception as e:
        print(f"[INFO] picamera2를 사용할 수 없어 USB 웹캠(index={CAMERA_INDEX})으로 대체합니다. ({e})")
        # Windows에서는 CAP_DSHOW를 붙여야 카메라 여러 개일 때 인덱스가 안정적으로 잡힘.
        # 라즈베리파이(Linux)에서는 이 백엔드가 없으므로 자동으로 기본 백엔드를 씀.
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not cap.isOpened():
            print(f"[WARN] index={CAMERA_INDEX} 카메라를 열지 못했습니다. CAMERA_INDEX 값을 확인하세요 "
                  f"(0_find_camera_index.py로 올바른 번호를 찾을 수 있습니다).")
        return cap


# =====================================================================
# 2. 차선 인식 (8_lec/2_lane_final.py 로직을 함수로 재구성)
# =====================================================================
# ---- Bird's Eye View 워프 기준 좌표 (필요 시 트랙에 맞게 재조정) ----
SRC_POINTS = np.array(
    [
        [200, 240],
        [420, 240],
        [639, 420],
        [0, 420],
    ],
    dtype=np.float32,
)

# ---- 차선 인식 파라미터 ----
ROI_Y_RATIO = 0.55
MIN_AREA = 200

BLUR_KSIZE = (45, 45)
MORPH_KSIZE = (5, 5)
MORPH_ITER_OPEN = 1
MORPH_ITER_CLOSE = 2

ADAPTIVE_METHOD = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
ADAPTIVE_TYPE = cv2.THRESH_BINARY
BLOCK_SIZE = 31
C_VALUE = -2

NUM_ROWS = 8
MODE = "predict"  # "strict" 또는 "predict"

DEFAULT_LANE_WIDTH = 220
MIN_LANE_WIDTH = 80
MAX_LANE_WIDTH = 400


def warp_image(image, src_points, width=FRAME_WIDTH, height=FRAME_HEIGHT):
    dst_points = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, h_mat, (width, height))
    return warped, h_mat


def project_point(pt_xy, h_mat):
    pt = np.array([[[pt_xy[0], pt_xy[1]]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, h_mat)
    return int(out[0][0][0]), int(out[0][0][1])


def detect_lane(frame):
    """
    입력: BGR 원본 프레임 (FRAME_WIDTH x FRAME_HEIGHT)
    출력: dict {
        "steering": -1.0 ~ 1.0 (None이면 차선 미검출, 음수=좌측으로, 양수=우측으로),
        "vis_warp": 시각화용 버드아이뷰 이미지,
        "vis_orig": 시각화용 원본 역투영 이미지,
        "mask": 이진화 마스크,
    }
    """
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    warp_frame, h_mat = warp_image(frame, SRC_POINTS, FRAME_WIDTH, FRAME_HEIGHT)
    h_inv = np.linalg.inv(h_mat)

    h, w = warp_frame.shape[:2]
    x_center = w // 2

    y_start = int(h * ROI_Y_RATIO)
    roi = warp_frame[y_start:h, 0:w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, BLUR_KSIZE, 0)

    block_size = BLOCK_SIZE if BLOCK_SIZE % 2 == 1 else BLOCK_SIZE + 1
    block_size = max(block_size, 3)
    mask = cv2.adaptiveThreshold(
        gray, 255, ADAPTIVE_METHOD, ADAPTIVE_TYPE, block_size, C_VALUE
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KSIZE)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITER_OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITER_CLOSE)

    roi_h, roi_w = mask.shape[:2]
    row_h = max(1, roi_h // NUM_ROWS)

    lefts_warp, rights_warp, centers_warp = [], [], []
    estimated_lane_width = None

    for i in range(NUM_ROWS - 1, -1, -1):
        y0 = i * row_h
        y1 = roi_h if i == NUM_ROWS - 1 else (i + 1) * row_h

        strip = mask[y0:y1, 0:roi_w]
        contours, _ = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        pts = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            pts.append((cx, cy))

        if not pts:
            continue

        pts.sort(key=lambda p: p[0])
        left_candidates = [p for p in pts if p[0] < x_center]
        right_candidates = [p for p in pts if p[0] >= x_center]

        left_strip = max(left_candidates, key=lambda p: p[0]) if left_candidates else None
        right_strip = min(right_candidates, key=lambda p: p[0]) if right_candidates else None

        def to_warp(p, y0=y0):
            return (p[0], y_start + y0 + p[1])

        left_warp = to_warp(left_strip) if left_strip is not None else None
        right_warp = to_warp(right_strip) if right_strip is not None else None

        if left_warp is not None and right_warp is not None:
            lane_w = int(np.clip(right_warp[0] - left_warp[0], MIN_LANE_WIDTH, MAX_LANE_WIDTH))
            estimated_lane_width = lane_w
            center_warp = (int((left_warp[0] + right_warp[0]) / 2), int((left_warp[1] + right_warp[1]) / 2))
            lefts_warp.append(left_warp)
            rights_warp.append(right_warp)
            centers_warp.append(center_warp)
            continue

        if MODE == "strict":
            continue

        lane_w = estimated_lane_width if estimated_lane_width is not None else DEFAULT_LANE_WIDTH

        if left_warp is not None and right_warp is None:
            right_warp = (int(left_warp[0] + lane_w), left_warp[1])
            center_warp = (int((left_warp[0] + right_warp[0]) / 2), left_warp[1])
            lefts_warp.append(left_warp)
            rights_warp.append(right_warp)
            centers_warp.append(center_warp)
        elif right_warp is not None and left_warp is None:
            left_warp = (int(right_warp[0] - lane_w), right_warp[1])
            center_warp = (int((left_warp[0] + right_warp[0]) / 2), right_warp[1])
            lefts_warp.append(left_warp)
            rights_warp.append(right_warp)
            centers_warp.append(center_warp)

    centers_warp.sort(key=lambda p: p[1])
    lefts_warp.sort(key=lambda p: p[1])
    rights_warp.sort(key=lambda p: p[1])

    steering = None
    vis_warp = None
    vis_orig = None

    if VISUALIZE:
        vis_warp = warp_frame.copy()
        cv2.rectangle(vis_warp, (0, y_start), (w - 1, h - 1), (255, 255, 0), 2)
        cv2.line(vis_warp, (x_center, y_start), (x_center, h), (0, 0, 255), 2)
        for (lx, ly) in lefts_warp:
            cv2.circle(vis_warp, (lx, ly), 7, (255, 0, 0), -1)
        for (rx, ry) in rights_warp:
            cv2.circle(vis_warp, (rx, ry), 7, (0, 255, 0), -1)
        for (cx, cy) in centers_warp:
            cv2.circle(vis_warp, (cx, cy), 9, (0, 255, 255), -1)

    if centers_warp:
        center_for_control = max(centers_warp, key=lambda p: p[1])
        error = x_center - center_for_control[0]
        steering = float(np.clip(error, -200, 200) / 200.0)
        if VISUALIZE:
            cv2.circle(vis_warp, center_for_control, 12, (0, 165, 255), -1)
            cv2.putText(
                vis_warp,
                f"mode={MODE} error={error}px steering={steering:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
    elif VISUALIZE:
        cv2.putText(
            vis_warp,
            f"mode={MODE} Lane not detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    if VISUALIZE:
        vis_orig = frame.copy()
        for p in SRC_POINTS.astype(int):
            cv2.circle(vis_orig, tuple(p), 6, (255, 255, 0), -1)
        for c_warp in centers_warp:
            cv2.circle(vis_orig, project_point(c_warp, h_inv), 7, (0, 255, 255), -1)
        for l_warp in lefts_warp:
            cv2.circle(vis_orig, project_point(l_warp, h_inv), 5, (255, 0, 0), -1)
        for r_warp in rights_warp:
            cv2.circle(vis_orig, project_point(r_warp, h_inv), 5, (0, 255, 0), -1)

    return {
        "steering": steering,
        "vis_warp": vis_warp,
        "vis_orig": vis_orig,
        "mask": mask,
    }


# =====================================================================
# 3. 신호등 색상 인식 (4_lec/4_traffic_detect_cam.py 로직을 함수로 재구성)
# =====================================================================
# 신호등은 보통 화면 위쪽(먼 거리)에 나타나므로, 차선 ROI(아래쪽)와
# 겹치지 않게 프레임 상단 일부만 잘라서 탐색합니다. 트랙/신호등 설치
# 높이에 맞춰 필요시 조정하세요.
TRAFFIC_ROI_Y_RATIO = 0.45
TRAFFIC_MIN_AREA = 300

LOWER_RED1 = np.array([0, 120, 70]);   UPPER_RED1 = np.array([10, 255, 255])
LOWER_RED2 = np.array([170, 120, 70]); UPPER_RED2 = np.array([180, 255, 255])
LOWER_YELLOW = np.array([15, 50, 50]); UPPER_YELLOW = np.array([35, 255, 255])
LOWER_GREEN = np.array([30, 60, 60]);  UPPER_GREEN = np.array([90, 255, 255])


def detect_traffic_light(frame):
    """
    입력: BGR 원본 프레임
    출력: dict {
        "status": "RED" / "YELLOW" / "GREEN" / None(미검출),
        "vis": 시각화용 프레임 (VISUALIZE=False면 None),
    }
    같은 프레임에서 여러 색이 동시에 검출되면 안전을 위해
    RED > YELLOW > GREEN 순으로 우선순위를 둡니다.
    """
    h, w = frame.shape[:2]
    y_cut = int(h * TRAFFIC_ROI_Y_RATIO)
    roi = frame[0:y_cut, 0:w]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    mask_red1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask_red2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_yellow = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
    mask_green = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)

    def max_area(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, None
        c = max(contours, key=cv2.contourArea)
        return cv2.contourArea(c), c

    area_red, cnt_red = max_area(mask_red)
    area_yellow, cnt_yellow = max_area(mask_yellow)
    area_green, cnt_green = max_area(mask_green)

    status = None
    chosen_cnt = None
    box_color = None
    if area_red > TRAFFIC_MIN_AREA:
        status, chosen_cnt, box_color = "RED", cnt_red, (0, 0, 255)
    elif area_yellow > TRAFFIC_MIN_AREA:
        status, chosen_cnt, box_color = "YELLOW", cnt_yellow, (0, 255, 255)
    elif area_green > TRAFFIC_MIN_AREA:
        status, chosen_cnt, box_color = "GREEN", cnt_green, (0, 255, 0)

    vis = None
    if VISUALIZE:
        vis = frame.copy()
        cv2.rectangle(vis, (0, 0), (w - 1, y_cut), (255, 255, 0), 1)
        if chosen_cnt is not None:
            x, y, bw, bh = cv2.boundingRect(chosen_cnt)
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), box_color, 2)
            cv2.putText(vis, status, (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    return {"status": status, "vis": vis}


# =====================================================================
# 4. 주행 판단 (차선 조향값 + 신호등 상태 -> 최종 조향/속도)
# =====================================================================
SPEED_GO = 0.6      # 평상시 정속 주행 속도 (0.0~1.0, 실제 PWM 매핑은 하드웨어에 맞게 조정)
SPEED_SLOW = 0.3    # 노란불 서행 속도
SPEED_STOP = 0.0
STEERING_WHEN_LANE_LOST = 0.0  # 차선을 잃었을 때 임시로 직진 유지(또는 마지막 값 유지 등 정책 선택)


def decide_control(steering, light_status):
    """
    차선 조향값(steering)과 신호등 상태(light_status)를 합쳐
    최종 (steering, speed)를 결정합니다.
    - RED    -> 정지
    - YELLOW -> 서행
    - GREEN/None(신호등 없음) -> 차선을 따라 정속 주행
    - 차선 미검출(steering=None) -> 직진 유지 + 감속 (정책은 트랙 상황에 맞게 조정)
    """
    if steering is None:
        steering_out = STEERING_WHEN_LANE_LOST
        speed_out = SPEED_SLOW
    else:
        steering_out = steering
        speed_out = SPEED_GO

    if light_status == "RED":
        speed_out = SPEED_STOP
    elif light_status == "YELLOW":
        speed_out = min(speed_out, SPEED_SLOW)
    # GREEN 또는 None(신호등 안 보임)이면 위에서 정한 speed_out 그대로 사용

    return steering_out, speed_out


# =====================================================================
# 4-1. 실제 하드웨어 제어 (라즈베리파이 GPIO: 조향 서보 + L298N류 모터드라이버)
# =====================================================================
# ---- ★ 배선에 맞게 반드시 수정하세요 (BCM 핀 번호 기준) ----
SERVO_PIN = 18       # 조향 서보모터 신호선 (PWM 가능한 핀)
MOTOR_IN1_PIN = 23   # 모터드라이버 IN1
MOTOR_IN2_PIN = 24   # 모터드라이버 IN2
MOTOR_ENA_PIN = 25   # 모터드라이버 ENA(속도 PWM). 보드에 이 핀이 없으면 None으로 바꾸세요.

# steering=+-1.0일 때 실제 서보 각도(도). 너무 크게 잡으면 링키지/바퀴가
# 무리할 수 있으니 처음엔 작게(15~20도) 시작해서 점점 늘리는 걸 추천합니다.
STEER_MAX_ANGLE = 30

_motor_controller = None
_motor_init_failed = False


class MotorController:
    """
    라즈베리파이 GPIO로 조향 서보 + L298N류(IN1/IN2/ENA) 모터드라이버를 제어합니다.
    TB6612 등 다른 드라이버도 IN1/IN2/PWM 구조가 동일하므로 핀 번호만 맞추면 그대로 씁니다.

    gpiozero 필요: pip install gpiozero
    (선택, 서보 떨림 감소용) pigpio 필요: pip install pigpio && sudo systemctl start pigpiod
    """

    def __init__(self):
        from gpiozero import AngularServo, Motor

        pin_factory = None
        try:
            from gpiozero.pins.pigpio import PiGPIOFactory

            pin_factory = PiGPIOFactory()
            print("[INFO] pigpio 핀 팩토리 사용 (서보 떨림 감소). 'sudo pigpiod'가 켜져 있어야 합니다.")
        except Exception as e:
            print(f"[WARN] pigpio를 사용할 수 없어 기본 핀 팩토리로 서보를 제어합니다({e}). 서보가 약간 떨릴 수 있습니다.")

        self.servo = AngularServo(
            SERVO_PIN,
            min_angle=-STEER_MAX_ANGLE,
            max_angle=STEER_MAX_ANGLE,
            min_pulse_width=0.0005,
            max_pulse_width=0.0025,
            pin_factory=pin_factory,
        )
        self.motor = Motor(
            forward=MOTOR_IN1_PIN,
            backward=MOTOR_IN2_PIN,
            enable=MOTOR_ENA_PIN,
            pin_factory=pin_factory,
        )

    def drive(self, steering, speed):
        angle = float(np.clip(steering, -1.0, 1.0)) * STEER_MAX_ANGLE
        self.servo.angle = angle

        speed = float(np.clip(speed, 0.0, 1.0))
        if speed <= 0.0:
            self.motor.stop()
        else:
            self.motor.forward(speed)

    def stop(self):
        self.motor.stop()
        self.servo.angle = 0

    def close(self):
        self.stop()
        self.servo.close()
        self.motor.close()


def send_to_motor(steering, speed):
    """
    steering(-1.0~1.0), speed(0.0~1.0)을 실제 라즈베리파이 GPIO 하드웨어로 내보냅니다.
    - 조향: 서보모터(앞바퀴 조향)
    - 구동: L298N류(IN1/IN2/ENA) 모터드라이버

    gpiozero가 없거나(예: 개발용 PC) GPIO 초기화에 실패하면 콘솔 로그만
    출력하고 계속 동작하도록 자동으로 대체합니다.
    """
    global _motor_controller, _motor_init_failed

    print(f"[CONTROL] steering={steering:+.2f}  speed={speed:.2f}")

    if _motor_init_failed:
        return

    if _motor_controller is None:
        try:
            _motor_controller = MotorController()
            print("[INFO] 모터 컨트롤러 초기화 완료 (서보 조향 + 모터드라이버 GPIO 제어 활성화)")
        except Exception as e:
            print(f"[WARN] 모터 하드웨어를 초기화할 수 없어 콘솔 로그로만 대체합니다. ({e})")
            _motor_init_failed = True
            return

    _motor_controller.drive(steering, speed)


# =====================================================================
# 4-2. 모니터 없이 브라우저로 디버그 화면 보기 (MJPEG 스트리밍)
# =====================================================================
# SSH로만 접속하는 환경(라즈베리파이에 모니터/키보드가 없는 경우)을 위한
# 기능입니다. 별도 설치(Flask, VNC 등) 없이 파이썬 표준 라이브러리만으로
# 동작합니다. 라즈베리파이에서 이 스크립트를 실행한 뒤,
# 노트북 브라우저에서 http://<라즈베리파이 IP>:8000 으로 접속하면
# 실시간 영상이 보입니다. (SSH에 쓰는 것과 같은 네트워크를 그대로 사용)
_stream_lock = threading.Lock()
_stream_frame = None  # 최신 프레임의 JPEG 바이트


class _MjpegHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html = (
                "<html><body style='margin:0;background:#111'>"
                "<img src='/stream.mjpg' style='width:100%25;display:block'>"
                "</body></html>"
            ).encode("utf-8")
            self.wfile.write(html)
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.end_headers()
            try:
                while True:
                    with _stream_lock:
                        frame = _stream_frame
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass  # 브라우저 탭을 닫으면 정상적으로 여기로 옴
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # 접속할 때마다 콘솔에 로그 찍히는 것 방지


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


def start_web_stream(port=WEB_STREAM_PORT):
    server = _ThreadingHTTPServer(("0.0.0.0", port), _MjpegHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"[INFO] 브라우저에서 http://<라즈베리파이 IP>:{port} 로 접속하면 디버그 화면이 보입니다.")
    return server


def update_stream_frame(bgr_image):
    global _stream_frame
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if ok:
        with _stream_lock:
            _stream_frame = buf.tobytes()


# =====================================================================
# 5. 메인 루프
# =====================================================================
def main():
    cap = open_camera(FRAME_WIDTH, FRAME_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. 연결 상태를 확인하세요.")

    if WEB_STREAM:
        start_web_stream(WEB_STREAM_PORT)

    frame_idx = 0
    last_steering = None
    last_light_status = None
    # 프레임 스킵(PROCESS_EVERY_N_FRAMES>1) 중에도 화면 표시를 이어가기 위해
    # 가장 최근 인식 결과를 캐시해 둡니다.
    lane_result = {"steering": None, "vis_warp": None, "vis_orig": None, "mask": None}
    traffic_result = {"status": None, "vis": None}

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARN] 프레임을 읽지 못했습니다.")
                break

            frame_idx += 1
            if frame_idx % PROCESS_EVERY_N_FRAMES == 0:
                lane_result = detect_lane(frame)
                traffic_result = detect_traffic_light(frame)

                last_steering = lane_result["steering"]
                last_light_status = traffic_result["status"]

            steering_out, speed_out = decide_control(last_steering, last_light_status)
            send_to_motor(steering_out, speed_out)

            if VISUALIZE:
                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                overlay = lane_result["vis_orig"] if lane_result["vis_orig"] is not None else frame.copy()
                if traffic_result["status"] is not None:
                    cv2.putText(
                        overlay,
                        f"LIGHT: {traffic_result['status']}",
                        (20, FRAME_HEIGHT - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                cv2.putText(
                    overlay,
                    f"FPS: {fps:.1f}",
                    (FRAME_WIDTH - 140, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                # 모니터가 연결되어 있을 때만(DEBUG_VIEW) 로컬 창을 띄웁니다.
                if DEBUG_VIEW:
                    cv2.imshow("Lane + Traffic Light (Original)", overlay)
                    if lane_result["vis_warp"] is not None:
                        cv2.imshow("Bird's Eye View", lane_result["vis_warp"])
                    if traffic_result["vis"] is not None:
                        cv2.imshow("Traffic Light Detection", traffic_result["vis"])

                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord("q"):
                        break

                # SSH만 쓰는 헤드리스 환경에서는 브라우저 스트림으로 대체.
                # (버드아이뷰 창을 오른쪽에 붙여서 한 화면으로 같이 보여줌)
                if WEB_STREAM:
                    if lane_result["vis_warp"] is not None:
                        combined = cv2.hconcat(
                            [overlay, cv2.resize(lane_result["vis_warp"], (overlay.shape[1] // 2, overlay.shape[0]))]
                        )
                    else:
                        combined = overlay
                    update_stream_frame(combined)

    finally:
        # 루프가 정상 종료/에러/Ctrl+C 어떤 경우로 빠져나오든
        # 모터가 계속 돌고 있지 않도록 반드시 정지시킵니다.
        if _motor_controller is not None:
            try:
                _motor_controller.stop()
                _motor_controller.close()
            except Exception:
                pass
        cap.release()
        if DEBUG_VIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

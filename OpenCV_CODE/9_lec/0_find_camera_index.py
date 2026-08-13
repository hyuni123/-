"""
연결된 카메라가 여러 개(노트북 내장캠 + 자동차 카메라 등)일 때,
어떤 인덱스가 어떤 카메라인지 확인하기 위한 보조 스크립트입니다.

실행하면 index 0부터 순서대로 창을 띄웁니다.
- 뜬 화면을 보고 "이게 자동차 카메라구나" 싶은 인덱스를 적어두세요.
- 아무 키나 누르면 다음 인덱스로 넘어갑니다.
- 5개(0~4)까지 확인 후 자동 종료됩니다.

확인한 인덱스는 1_lane_traffic_integrated.py 맨 위쪽의
CAMERA_INDEX 값에 넣어주세요.
"""

import cv2

MAX_INDEX_TO_CHECK = 5

for idx in range(MAX_INDEX_TO_CHECK):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[index {idx}] 카메라 없음/안 열림")
        cap.release()
        continue

    ret, frame = cap.read()
    if not ret or frame is None:
        print(f"[index {idx}] 열리긴 했지만 프레임을 못 읽음")
        cap.release()
        continue

    print(f"[index {idx}] 정상 캡처됨 -> 화면을 확인하세요. 아무 키나 누르면 다음으로 넘어갑니다. (esc/q로 중단)")
    cv2.putText(frame, f"CAMERA INDEX = {idx}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imshow(f"Camera index {idx} (press any key)", frame)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyAllWindows()
    cap.release()

    if key in (27, ord("q")):
        break

print("확인 끝. 자동차 카메라였던 인덱스를 CAMERA_INDEX에 넣어주세요.")

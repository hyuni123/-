# -*- coding: utf-8 -*-
"""
train_yolo.py

[이 파일이 하는 일]
roboflow에 라벨링해둔 사진들로 YOLO를 재학습시켜서 새로운 best.pt를 만든다.
(기존 yolo.py를 정리한 버전 - 학습 로직은 똑같고, 반복되던 3덩어리를 하나로 합침)

[전체 순서 - 처음 해보는 사람 기준]
1. roboflow.com 사이트에서 프로젝트 만들고 사진 업로드
2. 사진마다 장애물에 박스 그리고 클래스 이름 붙이기 (아래 "라벨링 시 클래스 이름" 참고)
   -> 이미 갖고 있는 person/car 사진들 + 새로 받은 장애물 사진들 다 라벨링
3. roboflow에서 "Generate" -> "Export" -> format은 "YOLOv8"(또는 YOLO11) 선택
4. Export 화면에서 나오는 curl 명령어를 복사해서 이 파일이 있는 폴더(3_lec)에서 실행
   (이 파일 맨 아래 "다운로드 방법" 참고 - 명령어 실행하면 data.yaml이 생김)
5. 아래 DATA_YAML 경로를 방금 받은 data.yaml 경로로 수정
6. 이 파일을 그냥 실행 (python train_yolo.py) -> 학습 시작
7. 학습 끝나면 runs/detect/exp_train/weights/best.pt 파일이 새로 생김
   -> 이 파일을 3_lec/best.pt 로 덮어쓰기(교체)하면 3_obstacle_avoid.py가 새 모델을 씀

[라벨링 시 클래스 이름 - 반드시 이 철자 그대로 사용]
  person       : 사람
  car          : 차
  traffic_light: 신호등  (이번엔 사진 없으니 나중에 따로)
  hill_sign    : 언덕 표지판
  right_sign   : T자 우회전 표지판
"""

from ultralytics import YOLO

### 0단계 : 설정값 ###
# roboflow에서 다운로드한 data.yaml의 실제 경로로 바꿀 것
DATA_YAML = "data.yaml"

# 밑바닥부터 학습하는 게 아니라, 이미 어느정도 학습된 작은 모델(yolov8n)에서 이어서 학습(전이학습)한다.
# -> 사진 몇백 장 정도로도 꽤 잘 학습됨. 처음엔 굳이 더 큰 모델(yolov8s 등) 안 써도 됨.
BASE_WEIGHTS = "yolov8n.pt"

EPOCHS = 30      # 전체 데이터를 몇 번 반복 학습할지. 사진이 적으면 50~100까지 늘려도 됨
IMG_SIZE = 640
BATCH = 16        # 컴퓨터 사양(특히 GPU 메모리) 낮으면 8로 줄이기
RUN_NAME = "exp_train"


### 1단계 : 모델 로드 ###
model = YOLO(BASE_WEIGHTS)


### 2단계 : 학습 (roboflow가 나눠준 train/val 데이터 자동 사용) ###
train_results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH,
    name=RUN_NAME,
)


### 3단계 : test 데이터로 최종 성능 확인 (선택 - roboflow에서 test로 나눈 데이터가 있을 때만) ###
try:
    test_metrics = model.val(data=DATA_YAML, split="test")
    print("TEST metrics:", test_metrics)
except Exception as e:
    print("test split 평가 생략 (test 데이터가 없거나 오류):", e)


print("\n학습 끝! 아래 경로에 새 best.pt가 생겼는지 확인하세요:")
print(f"  runs/detect/{RUN_NAME}/weights/best.pt")
print("이 파일을 3_lec/best.pt 로 이름 바꿔서 덮어쓰면 됩니다.")


"""
[roboflow 데이터 다운로드 방법]
roboflow 프로젝트 페이지에서 Export 누르면 아래처럼 생긴 명령어를 보여줌.
그걸 복사해서 이 train_yolo.py가 있는 폴더(3_lec)에서 터미널에 붙여넣기만 하면 됨.

  curl -L "https://app.roboflow.com/ds/여기에긴키값?key=여기도값" > roboflow.zip
  unzip roboflow.zip
  rm roboflow.zip

(윈도우 PowerShell이면 unzip 대신 아래처럼 압축 풀기)
  Expand-Archive roboflow.zip -DestinationPath . -Force
  Remove-Item roboflow.zip

압축을 풀면 이 폴더 안에 data.yaml, train/, valid/, test/ 폴더가 생김.
그러면 위 DATA_YAML = "data.yaml" 그대로 두고 이 파일 실행하면 됨.
"""

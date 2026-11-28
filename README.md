# introduction-to-pytorch

「딥러닝을 위한 파이토치 입문」의 5~12장 예제를 **현재 PyTorch(2.15)에 맞춰 다시 쓴 코드**다. 책을 따라 딥러닝 개발 흐름을 한 바퀴 훑으며 정리했다.

- 개념 정리(블로그 글): <https://dev-jonghoonpark.github.io/>
- 큰 예제의 단계별 해설: <https://dev-jonghoonpark.github.io/introduction-to-pytorch/>

## 실행

[uv](https://docs.astral.sh/uv/)가 필요하다.

```bash
uv sync
uv run python ch05_mlp/01_linear_regression.py

# 데이터와 에폭을 줄여 빠르게 끝까지 돌려 보기 (파일당 1분 안팎)
QUICK=1 uv run python ch06_cnn/03_resnet_cifar10.py
```

- 예제는 노트북이 아니라 `# %%` 셀 구분자가 들어간 `.py` 스크립트다. 그대로 실행해도 되고, VS Code에서 셀 단위로 실행해도 된다.
- 그림은 `outputs/<장>/`, 학습한 가중치는 `models/`, 내려받은 데이터는 `data/`에 저장된다(모두 git에서 제외).
- 장치는 CUDA, Apple Silicon(MPS), CPU 순으로 고른다. `PTINTRO_DEVICE=cpu`처럼 환경 변수로 강제할 수 있다.
- **macOS 14 이하에서는 MPS를 쓰지 않는다.** torch 2.15의 MPS 백엔드가 macOS 15에 추가된 Metal API를 호출해서, macOS 14에서는 `nn.Linear` 같은 기본 연산에서 프로세스가 죽는다. 이 경우 자동으로 CPU를 쓴다.
- CPU만 쓰면 CIFAR-10을 학습하는 예제(AlexNet, ResNet 등)는 기본 에폭으로 수십 분에서 수 시간이 걸린다. `QUICK=1`로 먼저 돌려 보는 것을 권한다.

### 교재 데이터

`data/reg.csv`, `data/kospi.csv`, `data/imgA.jpg`, `data/imgB.jpg`, `data/hfm/Cylinder2D_flower.mat`은 교재가 제공하는 예제 데이터라 저장소에 넣지 않았다. 교재의 예제 파일에서 꺼내 `data/` 아래에 두면 된다. CIFAR-10/100, MNIST, FashionMNIST와 사전 학습 가중치는 처음 실행할 때 자동으로 내려받는다.

## 구성

| 디렉터리 | 교재 | 내용 |
| --- | --- | --- |
| `ch05_mlp/` | 5장 인공 신경망 | 선형 회귀, 집값 예측 MLP, 활성화 함수, 손실 함수, 최적화 기법과 스케줄링, 교차 검증, 모델 파라미터 |
| `ch06_cnn/` | 6장 합성곱 신경망 | 합성곱·풀링 연산, AlexNet, ResNet |
| `ch07_rnn/` | 7장 순환 신경망 | RNN, LSTM, GRU로 KOSPI 종가 예측, Bi-LSTM으로 MNIST 분류 |
| `ch08_unsupervised/` | 8장 비지도 학습 | K-평균, 오토인코더 3종, GAN, DCGAN, 스타일 변이, 깊은 K-평균 |
| `ch09_improvement/` | 9장 성능 개선 | 정규화 기법, 조기 종료, 교란 라벨·교란 값, 라벨 스무딩, 데이터 불균형, 전이 학습, 모델 프리징, 의사 라벨링 |
| `ch10_visualization/` | 10장 시각화 | CAM, t-SNE와 PCA |
| `ch11_meta_learning/` | 11장 메타 학습 | MAML 회귀, MAML 분류 |
| `ch12_scientific/` | 12장 과학적 계산 | 유한차분법, 은닉 유체 메카니즘(HFM) |
| `src/ptintro/` | | 예제가 함께 쓰는 도구(장치 선택, 시드, 경로, `QUICK` 모드, 그림 저장) |
| `walkthroughs/`, `site/`, `tools/`, `docs/` | | 단계별 해설의 원본, 사이트 생성기, 실행 도구, 생성된 사이트 |

## 단계별 해설

완성된 코드는 한 번에 읽기 어렵다. 일곱 개는 **빈 파일에서 시작해 한 번에 한 가지씩 더해 가며 완성본에 도달하는** 순서로 다시 풀었다. 단계마다 이전 단계와의 diff, 그 단계의 코드를 실제로 돌린 출력을 함께 보여 준다. 마지막 단계의 코드는 이 저장소의 예제 스크립트와 같다(빌드할 때 검사한다).

| 시리즈 | 완성본 |
| --- | --- |
| [CNN](https://dev-jonghoonpark.github.io/introduction-to-pytorch/cnn/) | `ch06_cnn/03_resnet_cifar10.py` |
| [RNN](https://dev-jonghoonpark.github.io/introduction-to-pytorch/rnn/) | `ch07_rnn/_common.py`, `01_vanilla_rnn.py`, `02_lstm.py`, `03_gru.py` |
| [GAN](https://dev-jonghoonpark.github.io/introduction-to-pytorch/gan/) | `ch08_unsupervised/05_gan.py` |
| [깊은 K-평균](https://dev-jonghoonpark.github.io/introduction-to-pytorch/deep-kmeans/) | `ch08_unsupervised/08_deep_kmeans.py` |
| [의사 라벨링](https://dev-jonghoonpark.github.io/introduction-to-pytorch/pseudo-labeling/) | `ch09_improvement/09_pseudo_labeling.py` |
| [MAML](https://dev-jonghoonpark.github.io/introduction-to-pytorch/maml/) | `ch11_meta_learning/01_maml_regression.py` |
| [은닉 유체 메카니즘](https://dev-jonghoonpark.github.io/introduction-to-pytorch/hfm/) | `ch12_scientific/hfm/` |

```bash
uv run python tools/run_step.py gan all   # gan 시리즈의 demo를 다시 실행해 output.txt 갱신
uv run python site/build.py               # walkthroughs/ → docs/
```

구성 방식은 [annotated-transformer-step-by-step](https://github.com/dev-jonghoonpark/annotated-transformer-step-by-step)을 따랐다.

## 교재와 달라진 점

교재 코드는 Colab과 예전 PyTorch 기준이다. 공통으로 바꾼 것은 다음과 같다.

- Colab 전용 코드(`drive.mount` 등)를 없애고 로컬에서 바로 실행되게 했다.
- `pretrained=True` → `weights=...`, `torchvision.transforms` → `transforms.v2`, `torch.load(..., weights_only=True)`, `iter(loader).next()` → `next(iter(loader))` 등 현재 API로 바꿨다.
- 설치가 필요한 외부 패키지(`cv2`, `seaborn`, `imageio`, `madgrad`, `torchsummary`)는 PIL, matplotlib, scikit-learn, 파이토치 내장 기능으로 대체했다.
- 노트북에서도 CPU로 돌릴 수 있게 에폭과 데이터 크기를 줄였다. 교재의 값은 각 파일의 주석에 적었다.

교재 코드에서 동작이 의도와 달랐던 곳은 고쳤다. 주요한 것만 적는다.

- **6장 ResNet**: CPU에서 끝까지 돌릴 수 있게 채널 폭을 64에서 32로 줄였다. 10에폭(약 98분)에 평가 정확도 81.5%가 나온다.
- **7장 시계열**: 스케일러를 전체 데이터에 맞추던 것(데이터 누수)을 학습 구간에만 맞추도록 고쳤다.
- **8장 GAN**: 배치마다 생성자를 두 번 호출하던 것을 한 번으로 줄였다. 판별자는 로짓을 내고 `BCEWithLogitsLoss`를 쓴다.
- **8장 DCGAN**: 교재 구조(배치 정규화 없음, 301에폭)는 20에폭을 돌려도 회색 화면에서 벗어나지 못했다. DCGAN 논문의 설정대로 배치 정규화를 넣고 Adam의 β1을 0.5로 낮췄으며, 채널 수를 줄여 CPU에서 5에폭(약 30분)에 옷 모양이 나오게 했다.
- **8장 스타일 변이**: 최적화 함수에 가중치를 곱하지 않은 손실을 돌려주던 것을 고쳤다.
- **9장 조기 종료**: 최저 손실을 갱신하지 않아 실제로는 멈추지 않던 것을 고쳤다.
- **9장 의사 라벨링**: 클래스 균형을 맞추지 못하던 분할 함수를 고치고, 효과가 없던 의사 라벨 손실 가중치(1e-4)를 올렸다.
- **11장 MAML**: 2차 미분 옵션이 빠져 사실상 1차 근사였던 것을 2차 미분으로 고쳤다(1차 근사는 플래그로 선택). 분류 예제는 항상 같은 5개 클래스로만 과제를 만들던 것을 과제마다 새로 뽑도록 고쳤다.
- **12장 HFM**: 가중치 초기화가 반영되지 않던 순서 문제와, 평가할 때 입력 정규화 통계가 학습 때와 달라지던 문제를 고쳤다.

장별로 더 자세한 차이는 각 파일 맨 위의 설명과 주석에 있다.

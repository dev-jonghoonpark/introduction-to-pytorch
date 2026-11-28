# 모델 저장하고 불러오기

> 가중치를 파일로, 파일을 다시 생성자로

학습이 끝나면 생성자의 가중치는 메모리에만 있다. 프로그램이 끝나면 사라진다. 가중치를 파일로 저장해 두면 다시 학습하지 않고도 그림을 만들 수 있다. 그림을 만드는 데는 생성자만 있으면 된다. 판별자는 학습을 돕는 상대였다.

이번 단계에서 추가되는 것:

- **`GENERATOR_PATH`, `DISCRIMINATOR_PATH`**: 저장할 파일 경로. `MODEL_DIR`은 `ptintro`가 정해 둔 `models/` 폴더다.
- **`save_models(generator, discriminator)`**: 두 모델의 `state_dict()`를 각각 파일로 저장한다. `state_dict()`는 파라미터 이름과 텐서를 짝지은 사전이다.
- **`load_generator(device)`**: `Generator()`를 새로 만들고, 파일에서 읽은 텐서를 `load_state_dict`로 채워 돌려준다.
- **`torch.load(..., map_location=device, weights_only=True)`**: `map_location`은 텐서를 어느 장치로 읽어 올지를 정하고, `weights_only=True`는 파일에서 텐서 같은 데이터만 읽고 임의의 파이썬 객체는 만들지 않게 한다.

## 실행 결과에서 볼 것

- 파일은 생성자 6.0 MB, 판별자 5.8 MB다.
- 생성자 파일에는 항목이 8개 있다. `net.0.weight (256, 128)`처럼 이름과 모양이 찍힌다. `net.0`은 `nn.Sequential`의 0번째 층이라는 뜻이다. `Linear` 4개가 각각 weight와 bias를 가져 8개다. `LeakyReLU`, `Tanh`, `Unflatten`은 파라미터가 없어 번호가 하나씩 건너뛴다(0, 2, 4, 6).
- 숫자가 1,493,520개이고 하나에 4바이트라 6.0 MB다. 파일 크기와 맞는다. 파일에는 숫자만 들어 있고, 층을 어떻게 쌓았는지는 들어 있지 않다.
- `load_generator`가 돌려준 것은 원래 것과 다른 객체다(`False`). 그런데 같은 잡음을 넣으면 출력 차이가 0.000000이다. 새로 만든 `Generator()`와는 0.243175만큼 다르다. 가중치가 같으면 같은 그림이 나온다.
- 생성자의 가중치를 `Discriminator()`에 넣으면 `RuntimeError`가 난다. 판별자에는 `net.1.weight`가 있어야 하는데 파일에는 없다는 식으로 맞지 않는 이름을 알려 준다. 불러올 때는 저장할 때와 같은 클래스가 있어야 한다.

## 참고

### 모델 전체가 아니라 `state_dict`를 저장하는 이유

`torch.save(generator, 경로)`처럼 모델 객체를 통째로 저장할 수도 있다. 그 경우 파일을 읽을 때 `Generator` 클래스가 저장할 때와 같은 위치에 같은 이름으로 있어야 하고, 읽는 과정에서 파일에 든 임의의 코드가 실행될 수 있다. `state_dict`는 텐서만 든 사전이라 `weights_only=True`로 안전하게 읽을 수 있다.

### 판별자는 왜 저장하는가

그림을 만드는 데는 쓰지 않는다. 나중에 학습을 이어서 하려면 판별자도 같은 시점의 것이 있어야 하므로 함께 저장해 둔다. 불러오는 함수는 생성자 것만 만들었다.

### `map_location=device`

GPU에서 저장한 파일에는 "이 텐서는 GPU에 있었다"는 정보가 같이 들어간다. GPU가 없는 컴퓨터에서 그대로 읽으면 오류가 난다. `map_location`을 주면 읽으면서 지정한 장치로 옮긴다.

### demo가 파일을 쓰는 위치

`save_models`는 완성본과 같은 `models/fmnist_gan_generator.pth`, `models/fmnist_gan_discriminator.pth`에 저장한다. 이 demo는 학습하지 않은 모델을 저장하므로, 완성본을 실행해 만들어 둔 가중치가 있다면 덮어쓴다.

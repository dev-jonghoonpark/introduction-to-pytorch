import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from deep_kmeans import LATENT_SIZE, Decoder, Encoder, load_data
from torch import nn

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
device = torch.device("cpu")
train_x, test_x, _ = load_data(device)

# demo는 1분 안에 끝나야 하므로 학습 이미지 60,000장 가운데 6,000장만 쓴다
N_TRAIN, N_TEST, EPOCHS = 6000, 1000, 10
train_x, test_x = train_x[:N_TRAIN], test_x[:N_TEST]

torch.manual_seed(2)
encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)

print("1) 디코더는 인코더를 거꾸로 밟는다")
with torch.no_grad():
    h = encoder(test_x[:4])
    print(f"   {'z':<24}{tuple(h.shape)}  ← 잠재 변수")
    for layer in decoder.net:
        h = layer(h)
        if not isinstance(layer, nn.ReLU | nn.Sigmoid):
            print(f"   {type(layer).__name__:<24}{tuple(h.shape)}")
print(
    f"   출력 값 범위 {h.min().item():.3f}~{h.max().item():.3f}  ← 마지막 Sigmoid 때문에 입력처럼 0~1 사이"
)
print()

print("2) 전치 합성곱 출력 크기 = (입력 - 1) × stride + 커널 (+ output_padding)")
print(f"   4 → (4 - 1) × 1 + 3 = {(4 - 1) * 1 + 3}")
print(f"   6 → (6 - 1) × 2 + 3 = {(6 - 1) * 2 + 3}")
print(f"   13 → (13 - 1) × 2 + 3 = {(13 - 1) * 2 + 3},  여기에 output_padding=1 을 더해 28")
print()


def test_loss(encoder, decoder) -> float:
    with torch.no_grad():
        return nn.functional.mse_loss(decoder(encoder(test_x)), test_x).item()


def train_autoencoder(encoder, decoder) -> list[float]:
    """복원 손실만으로 EPOCHS 에폭 학습하고, 에폭마다 잰 테스트 복원 손실을 돌려준다."""
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=1e-3)
    history = []
    for _ in range(EPOCHS):
        for idx in torch.randperm(N_TRAIN).split(128):
            x = train_x[idx]
            loss = nn.functional.mse_loss(decoder(encoder(x)), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history.append(test_loss(encoder, decoder))
    return history


print("3) 복원 손실(MSE)만으로 오토인코더를 학습해 본다")
print(f"   (학습 {N_TRAIN:,}장, 테스트 {N_TEST:,}장, {EPOCHS} 에폭으로 줄여서 실행. 시드 2)")
with torch.no_grad():
    before = decoder(encoder(test_x[:10]))
print(f"   에폭  0   테스트 복원 손실 {test_loss(encoder, decoder):.4f}  ← 학습 전")
for epoch, value in enumerate(train_autoencoder(encoder, decoder)):
    print(f"   에폭 {epoch + 1:2d}   테스트 복원 손실 {value:.4f}")
print("   → 라벨 없이 '입력 = 정답'으로만 학습했는데 손실이 줄어든다")
print()

print("4) 복원 결과 (위: 입력, 가운데: 학습 전 복원, 아래: 학습 후 복원)")
with torch.no_grad():
    after = decoder(encoder(test_x[:10]))
fig, axes = plt.subplots(3, 10, figsize=(8, 2.6))
for row, (images, name) in enumerate(
    [(test_x[:10], "input"), (before, "before"), (after, "after")]
):
    for col in range(10):
        axes[row, col].imshow(images[col, 0], cmap="gray", vmin=0, vmax=1)
        axes[row, col].axis("off")
    axes[row, 0].set_title(name, fontsize=8, loc="left")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "reconstruction.png", dpi=100, bbox_inches="tight")
print("[[image:reconstruction]]")
print()

print("5) 같은 코드를 시드만 0으로 바꿔 다시 학습하면")
torch.manual_seed(0)
encoder0, decoder0 = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
history = train_autoencoder(encoder0, decoder0)
print("   에폭별 테스트 복원 손실:", " ".join(f"{v:.3f}" for v in history))
print(
    f"   → 이 시드에서는 {EPOCHS} 에폭(= {EPOCHS * len(torch.randperm(N_TRAIN).split(128))} 스텝) 안에 손실이 거의 줄지 않았다. 출발점에 따라 초반이 느릴 수 있다"
)

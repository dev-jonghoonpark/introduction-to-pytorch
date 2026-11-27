import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from gan import BATCH_SIZE, Discriminator, Generator, make_loader, sample_noise

torch.manual_seed(0)
device = torch.device("cpu")

print("1) 진짜 그림을 배치로 꺼내기: make_loader()")
loader = make_loader()
real, labels = next(iter(loader))
print(
    f"   전체 그림 수: {len(loader.dataset):,}장, 배치 크기 {BATCH_SIZE} → 한 에폭에 배치 {len(loader)}개"
)
print(f"   배치 하나   : {tuple(real.shape)}  ← 생성자 출력과 같은 (장수, 1, 28, 28)")
print(
    f"   라벨        : {tuple(labels.shape)}, 앞 8개 {labels[:8].tolist()}  ← 옷 종류 번호. GAN은 쓰지 않는다"
)
print()

print("2) 값의 범위를 생성자와 맞춘다")
raw = loader.dataset.data  # 변환을 거치기 전의 원본 (uint8)
print(
    f"   파일에 든 원본       : 최솟값 {raw.min().item():4d},  최댓값 {raw.max().item():4d}   (정수 0~255)"
)
scaled = raw[:BATCH_SIZE].float() / 255
print(f"   ToDtype(scale=True) : 최솟값 {scaled.min():4.1f},  최댓값 {scaled.max():4.1f}   (0~1)")
print(
    f"   Normalize(0.5, 0.5) : 최솟값 {real.min():4.1f},  최댓값 {real.max():4.1f}   (-1~1)  ← (x - 0.5) / 0.5"
)
generator = Generator().to(device)
fake = generator(sample_noise(BATCH_SIZE, device)).detach()
print(
    f"   생성자 출력(학습 전): 최솟값 {fake.min():4.1f},  최댓값 {fake.max():4.1f}   (Tanh라 -1~1 안)"
)
print(
    f"   진짜 그림에서 값이 정확히 -1(검정 배경)인 픽셀의 비율: {(real == -1).float().mean():.1%}"
)
print()

print("3) 진짜(위)와 학습 전 가짜(아래)")
fig, axes = plt.subplots(2, 8, figsize=(8, 2.3))
for col in range(8):
    axes[0, col].imshow(real[col, 0], cmap="gray", vmin=-1, vmax=1)
    axes[1, col].imshow(fake[col, 0], cmap="gray", vmin=-1, vmax=1)
    axes[0, col].axis("off")
    axes[1, col].axis("off")
axes[0, 0].set_title("real", fontsize=9, loc="left")
axes[1, 0].set_title("fake (untrained)", fontsize=9, loc="left")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "real_vs_fake.png", dpi=100, bbox_inches="tight")
print("[[image:real_vs_fake]]")
print()

print("4) 학습 전 판별자는 둘을 구분하지 못한다")
discriminator = Discriminator().to(device).eval()
with torch.no_grad():
    p_real = discriminator(real).sigmoid().mean()
    p_fake = discriminator(fake).sigmoid().mean()
print(f"   진짜 {BATCH_SIZE}장에 준 '진짜일 확률'의 평균: {p_real:.3f}")
print(f"   가짜 {BATCH_SIZE}장에 준 '진짜일 확률'의 평균: {p_fake:.3f}")
print("   → 사람 눈에는 뻔히 다른데 판별자는 둘 다 0.5 근처다. 다음 단계에서 판별자를 가르친다")

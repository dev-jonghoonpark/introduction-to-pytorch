import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from gan import LATENT_SIZE, Generator, sample_noise

torch.manual_seed(0)
device = torch.device("cpu")

print("1) 잡음 벡터 만들기: sample_noise(8, device)")
z = sample_noise(8, device)
print(f"   모양        : {tuple(z.shape)}  ← (그림 장수, LATENT_SIZE={LATENT_SIZE})")
print(
    f"   평균 / 표준편차: {z.mean():+.3f} / {z.std():.3f}  ← 표준 정규 분포(평균 0, 표준편차 1)에서 뽑았다"
)
print("   0번 벡터의 앞 5칸:", " ".join(f"{v:+.2f}" for v in z[0, :5].tolist()))
print()

print("2) 생성자에 넣기: Generator()(z)")
generator = Generator().to(device)
fake = generator(z)
print(f"   입력 {tuple(z.shape)}  →  출력 {tuple(fake.shape)}  ← (장수, 채널 1, 세로 28, 가로 28)")
print("   층마다 바뀌는 모양:")
x = z
for layer in generator.net:
    x = layer(x)
    if not isinstance(layer, torch.nn.LeakyReLU):
        print(f"     {layer.__class__.__name__:<10} → {tuple(x.shape)}")
n_params = sum(p.numel() for p in generator.parameters())
print(f"   파라미터 수: {n_params:,}")
print()

print("3) 출력값의 범위")
print(f"   최솟값 {fake.min():+.3f}, 최댓값 {fake.max():+.3f}  ← Tanh 때문에 항상 -1과 1 사이")
print(
    f"   평균   {fake.mean():+.3f}, 표준편차 {fake.std():.3f}  ← 학습 전이라 0 근처에 몰려 있다(회색)"
)
print()

print("4) 같은 잡음이면 같은 그림, 다른 잡음이면 다른 그림")
again = generator(z)
other = generator(sample_noise(8, device))
print(f"   같은 z를 다시 넣었을 때 차이의 최댓값: {(fake - again).abs().max():.3f}")
print(f"   다른 z를 넣었을 때 차이의 최댓값     : {(fake - other).abs().max():.3f}")
print("   → 생성자 안에는 무작위가 없다. 그림을 바꾸는 것은 잡음 z뿐이다")
print()

print("5) 학습 전 생성자가 만든 그림 8장 (-1은 검정, +1은 흰색)")
fig, axes = plt.subplots(1, 8, figsize=(8, 1.2))
for ax, img in zip(axes, fake.detach()):
    ax.imshow(img[0], cmap="gray", vmin=-1, vmax=1)
    ax.axis("off")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "untrained.png", dpi=100, bbox_inches="tight")
print("[[image:untrained]]")
print("   → 옷 모양은 전혀 없다. 가중치가 무작위라서 잡음을 다른 잡음으로 바꿨을 뿐이다")

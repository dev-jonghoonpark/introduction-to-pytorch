import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from resnet import BATCH_SIZE, CLASSES, make_loaders

torch.manual_seed(0)

print("1) 로더 만들기: make_loaders()")
trainloader, testloader = make_loaders()
trainset, testset = trainloader.dataset, testloader.dataset
print(
    f"   학습용 {len(trainset):,}장 → 배치 {len(trainloader)}개 (한 배치 {BATCH_SIZE}장, 순서를 섞는다)"
)
print(f"   평가용 {len(testset):,}장 → 배치 {len(testloader)}개 (섞지 않는다)")
print(f"   클래스 {len(CLASSES)}개: {', '.join(CLASSES)}")
print()

print("2) 이미지 한 장: trainset[0]")
image, label = trainset[0]
print(f"   모양  : {tuple(image.shape)}  ← (채널 3, 세로 32, 가로 32)")
print(f"   자료형: {image.dtype}")
print(f"   라벨  : {label}  ← CLASSES[{label}] = '{CLASSES[label]}'")
print(f"   숫자의 개수: 3 × 32 × 32 = {image.numel():,}")
print()

print("3) 채널 = 색 하나의 밝기 지도")
raw = torch.from_numpy(trainset.data[0])  # 변환 전 원본: (32, 32, 3), 0~255 정수
print(
    f"   변환 전 원본의 모양: {tuple(raw.shape)}, 값의 범위 {raw.min()}~{raw.max()}  ← (세로, 가로, 채널)"
)
print("   맨 왼쪽 위 픽셀 한 칸   R      G      B")
print(f"     원본 (0~255)       {raw[0, 0, 0]:4d}   {raw[0, 0, 1]:4d}   {raw[0, 0, 2]:4d}")
r, g, b = image[:, 0, 0].tolist()
print(f"     변환 뒤 (-1~1)   {r:+.3f} {g:+.3f} {b:+.3f}  ← (값/255 - 0.5) / 0.5")
print(f"   변환 뒤 전체의 최솟값 {image.min():+.3f}, 최댓값 {image.max():+.3f}")
print(
    "   채널별 평균: " + ", ".join(f"{n} {v:+.3f}" for n, v in zip("RGB", image.mean(dim=(1, 2))))
)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shown = image * 0.5 + 0.5  # 그림으로 볼 때는 정규화를 되돌려 0~1로
fig, axes = plt.subplots(1, 4, figsize=(8, 2.3))
axes[0].imshow(shown.permute(1, 2, 0).numpy())
axes[0].set_title(f"image ({CLASSES[label]})", fontsize=9)
for ax, channel, name in zip(axes[1:], shown, ["R", "G", "B"]):
    ax.imshow(channel.numpy(), cmap="gray", vmin=0, vmax=1)  # 밝을수록 그 색이 강하다
    ax.set_title(f"channel {name}  (32, 32)", fontsize=9)
for ax in axes:
    ax.axis("off")
fig.savefig(image_dir / "channels.png", dpi=100, bbox_inches="tight")
print("[[image:channels]]")
print("   → 컬러 이미지 한 장은 32×32 크기의 밝기 지도 3장을 겹친 것이다")
print()

print("4) 배치 하나: next(iter(trainloader))")
images, labels = next(iter(trainloader))
print(f"   이미지: {tuple(images.shape)}  ← (장수, 채널, 세로, 가로)")
print(f"   라벨  : {tuple(labels.shape)}, 앞의 8개 {labels[:8].tolist()}")
print("   → 앞으로 모든 층은 이 4차원 모양 (장수, 채널, 세로, 가로)을 받고 내놓는다")
print()

print("5) 배치의 앞 16장")
fig, axes = plt.subplots(2, 8, figsize=(8, 2.4))
for ax, img, lab in zip(axes.flat, images, labels):
    ax.imshow((img * 0.5 + 0.5).permute(1, 2, 0).numpy())
    ax.set_title(CLASSES[lab], fontsize=8)
    ax.axis("off")
fig.savefig(image_dir / "samples.png", dpi=100, bbox_inches="tight")
print("[[image:samples]]")
print()

print("6) 클래스마다 몇 장씩인가")
counts = torch.bincount(torch.tensor(trainset.targets), minlength=10)
print("   학습용: " + ", ".join(f"{n} {c}" for n, c in zip(CLASSES, counts.tolist())))
print(
    f"   → 10개 클래스가 똑같이 5,000장씩이다. 아무거나 찍으면 정확도는 {100 / len(CLASSES):.0f}%다"
)

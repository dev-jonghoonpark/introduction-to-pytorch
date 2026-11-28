import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from resnet import CLASSES, ConvNet, PlainBlock, make_loaders
from torch import nn

torch.manual_seed(0)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def count(module):
    return sum(p.numel() for p in module.parameters())


trainloader, _ = make_loaders()
images, labels = next(iter(trainloader))

print("1) 블록을 묶음마다 1개씩 쌓은 분류기: ConvNet(PlainBlock, [1, 1, 1, 1], width=8)")
model = ConvNet(PlainBlock, [1, 1, 1, 1], width=8)
print("   부분       하는 일                         출력 모양               파라미터")
x = images
stages = []
rows = [
    ("base", "conv3x3 + BN + ReLU"),
    ("layer1", "블록 1개, stride 1"),
    ("layer2", "블록 1개, 첫 합성곱 stride 2"),
    ("layer3", "블록 1개, 첫 합성곱 stride 2"),
    ("layer4", "블록 1개, 첫 합성곱 stride 2"),
    ("head", "전역 평균 풀링 + Linear"),
]
print(f"   입력                                       {tuple(x.shape)!s:<22}")
with torch.no_grad():
    for name, what in rows:
        part = getattr(model, name)
        x = part(x)
        stages.append((name, x))
        print(f"   {name:<8}   {what:<28}  {tuple(x.shape)!s:<22} {count(part):>8,}")
print(f"   합계                                                              {count(model):>8,}")
print("   → 세로·가로는 32 → 32 → 16 → 8 → 4로 줄고, 채널은 8 → 8 → 16 → 32 → 64로 는다")
print("   → 가중치가 있는 층: base의 합성곱 1 + 블록 4개 × 합성곱 2 + Linear 1 = 10층")
print()

print("2) 묶음을 지날 때마다 특징 맵이 어떻게 달라지나 (사진 한 장, 채널 4개씩)")
fig, axes = plt.subplots(4, 6, figsize=(8, 5.4))
for col, (name, feat) in enumerate([("input", images)] + stages[:5]):
    for r in range(4):
        ax = axes[r, col]
        if name == "input":
            ax.imshow((feat[0] * 0.5 + 0.5).permute(1, 2, 0).numpy()) if r == 0 else None
        else:
            ax.imshow(feat[0, r].numpy(), cmap="gray")
        ax.axis("off")
    size = feat.shape[-1]
    axes[0, col].set_title(f"{name}\n{feat.shape[1]} x {size} x {size}", fontsize=9)
fig.savefig(image_dir / "stages.png", dpi=100, bbox_inches="tight")
print("[[image:stages]]")
print(
    "   → 뒤로 갈수록 한 칸이 사진의 넓은 영역을 대표한다. layer4의 4×4 지도는 한 칸이 사진의 8×8 구역에 해당한다"
)
print()

print("3) 블록 수와 폭(width)을 바꾸면")
print("   블록 수          width   층 수    파라미터")
for num_blocks, width in [
    ([1, 1, 1, 1], 8),
    ([1, 1, 1, 1], 16),
    ([2, 2, 2, 2], 16),
    ([2, 2, 2, 2], 32),
    ([2, 2, 2, 2], 64),
    ([3, 4, 6, 3], 64),
]:
    net = ConvNet(PlainBlock, num_blocks, width=width)
    print(f"   {num_blocks!s:<14}  {width:>4}    {2 * sum(num_blocks) + 2:>3}   {count(net):>11,}")
print(
    "   → 블록 수는 깊이를, width는 층마다의 필터 수를 정한다. width를 두 배로 하면 파라미터는 약 네 배가 된다"
)
print()

print("4) 학습 전 모델의 출력")
criterion = nn.CrossEntropyLoss()
with torch.no_grad():
    scores = model(images)
    loss = criterion(scores, labels)
    predicted = scores.argmax(dim=1)
print(f"   입력 {tuple(images.shape)} → 점수 {tuple(scores.shape)}")
print(f"   손실 {loss:.3f}  ← 10개를 똑같은 확률로 찍을 때의 손실 ln(10) = {math.log(10):.3f} 근처")
print(
    f"   128장 가운데 맞힌 것 {(predicted == labels).sum().item()}장 ({(predicted == labels).float().mean():.1%})  ← 찍는 수준(10%)"
)
counts = torch.bincount(predicted, minlength=10)
print(
    "   예측한 클래스의 분포: "
    + ", ".join(f"{n} {c}" for n, c in zip(CLASSES, counts.tolist()) if c)
)
print("   → 모양은 맞게 나온다. 가중치가 무작위라 답은 맞지 않는다. 다음 단계에서 학습시킨다")

import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from resnet import CLASSES, conv3x3, make_loaders
from torch import nn

torch.manual_seed(0)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)

print("1) 필터 한 장이 하는 계산: 3×3 칸을 겹쳐 놓고, 곱해서 더한다")
# 왼쪽 4칸은 어둡고(0) 오른쪽 4칸은 밝은(1) 6×8 그림
toy = torch.zeros(1, 1, 6, 8)
toy[..., 4:] = 1.0
vertical = torch.tensor([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
print("   입력의 한 줄 (모든 줄이 같다):", " ".join(f"{v:.0f}" for v in toy[0, 0, 0].tolist()))
print("   필터 (왼쪽 열은 빼고 오른쪽 열은 더한다):")
for row in vertical.tolist():
    print("      " + " ".join(f"{v:+.0f}" for v in row))
conv = nn.Conv2d(1, 1, kernel_size=3, bias=False)
with torch.no_grad():
    conv.weight.copy_(vertical.reshape(1, 1, 3, 3))  # 가중치 자리에 필터를 손으로 넣는다
    out = conv(toy)
print(f"   입력 {tuple(toy.shape)} → 출력 {tuple(out.shape)}")
print("   출력의 한 줄 (모든 줄이 같다):", " ".join(f"{v:.0f}" for v in out[0, 0, 0].tolist()))
patch = toy[0, 0, 0:3, 2:5]
print(
    f"   직접 계산: 0행 2~4열 조각 × 필터의 합 = {(patch * vertical).sum():.0f}  ← 출력 (0, 2) 칸과 같다"
)
print(
    "   → 밝기가 그대로인 곳은 0, 어두움→밝음으로 바뀌는 자리만 3이다. 이 필터는 '세로 경계'에 반응한다"
)
print()

print("2) 같은 필터를 진짜 사진에")
trainloader, _ = make_loaders()
image, label = trainloader.dataset[INDEX := 4]
gray = image.mean(dim=0, keepdim=True)[None]  # 세 채널을 평균해 흑백 한 장으로: (1, 1, 32, 32)
filters = {
    "vertical edge": vertical,
    "horizontal edge": vertical.T,
    "blur": torch.full((3, 3), 1 / 9),
}
bank = nn.Conv2d(1, len(filters), kernel_size=3, padding=1, bias=False)
with torch.no_grad():
    bank.weight.copy_(torch.stack(list(filters.values())).unsqueeze(1))
    maps = bank(gray)
print(f"   학습용 {INDEX}번 사진 ({CLASSES[label]})을 흑백으로: {tuple(gray.shape)}")
print(f"   필터 3장을 가중치로 넣은 Conv2d(1, 3, 3, padding=1): 가중치 {tuple(bank.weight.shape)}")
print(
    f"   출력: {tuple(maps.shape)}  ← 필터 한 장마다 결과 한 장. 이 결과를 '특징 맵'이라고 부른다"
)
fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
axes[0].imshow(gray[0, 0].numpy(), cmap="gray")
axes[0].set_title("input (gray)", fontsize=9)
for ax, name, fmap in zip(axes[1:], filters, maps[0]):
    ax.imshow(fmap.numpy() if name == "blur" else fmap.abs().numpy(), cmap="gray")
    ax.set_title(name, fontsize=9)
for ax in axes:
    ax.axis("off")
fig.savefig(image_dir / "edges.png", dpi=100, bbox_inches="tight")
print("[[image:edges]]")
print(
    "   → 세로 경계 필터는 세로 윤곽에, 가로 경계 필터는 가로 윤곽에서 밝다. 값이 고른 필터는 사진을 흐리게 한다"
)
print("   → 필터에 어떤 숫자가 들어 있느냐가 '무엇을 찾을지'를 정한다")
print()

print("3) 이 코드가 쓸 합성곱: conv3x3(3, 16)")
layer = conv3x3(3, 16)
x = image[None]  # (1, 3, 32, 32)
y = layer(x)
print(f"   가중치 모양: {tuple(layer.weight.shape)}  ← (필터 16장, 입력 채널 3, 세로 3, 가로 3)")
print(f"   파라미터 수: 16 × 3 × 3 × 3 = {layer.weight.numel()}  (편향 없음)")
print(f"   입력 {tuple(x.shape)} → 출력 {tuple(y.shape)}  ← 채널 수 = 필터 수")
manual = (x[0, :, 9:12, 19:22] * layer.weight[5]).sum()
print(f"   출력 [5번 필터, 10행, 20열] = {y[0, 5, 10, 20]:+.4f}")
print(f"   직접 계산 (입력 3채널의 3×3 조각 27칸 × 5번 필터 27칸의 합) = {manual:+.4f}")
print("   → 입력이 3채널이면 필터 한 장도 3겹이다. 27칸을 곱해 더한 숫자 하나가 출력 한 칸이다")
print()

print("4) 출력 크기: (입력 + 2×padding - 필터 크기) // stride + 1")
print("   필터 K  stride S  padding P │  공식   실제 출력")
for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 0), (5, 1, 2), (1, 1, 0), (1, 2, 0)]:
    actual = nn.Conv2d(3, 16, k, stride=s, padding=p)(x)
    note = {
        (3, 1, 1): "  ← conv3x3(stride=1): 크기 그대로",
        (3, 2, 1): "  ← conv3x3(stride=2): 절반",
    }
    print(
        f"      {k}        {s}          {p}     │   {(32 + 2 * p - k) // s + 1:2d}    {tuple(actual.shape)}"
        + note.get((k, s, p), "")
    )
print(
    "   → padding 없이 3×3을 쓰면 가장자리 한 줄씩이 사라져 32가 30이 된다. 둘레에 0을 한 줄 두르면(padding=1) 32가 유지된다"
)
print("   → stride=2는 필터를 두 칸씩 옮긴다. 출력의 세로와 가로가 절반이 된다")
print()

print("5) 무작위 필터 16장이 만든 특징 맵 (학습 전)")
fig, axes = plt.subplots(2, 8, figsize=(8, 2.2))
for ax, fmap in zip(axes.flat, y[0].detach()):
    ax.imshow(fmap.numpy(), cmap="gray")
    ax.axis("off")
fig.savefig(image_dir / "feature-maps.png", dpi=100, bbox_inches="tight")
print("[[image:feature-maps]]")
print(
    "   → 필터마다 사진의 다른 부분이 밝다. 지금은 숫자가 무작위라 무엇을 찾는지 정해져 있지 않다"
)
print("   → 학습은 이 필터 432칸의 숫자를 분류에 쓸모 있는 쪽으로 고치는 일이다")
print()

print("6) 같은 일을 nn.Linear로 하면")
linear_params = (3 * 32 * 32) * (16 * 32 * 32) + 16 * 32 * 32
print(f"   Linear(3,072 → 16,384): 파라미터 {linear_params:,}개")
print(f"   conv3x3(3, 16)        : 파라미터 {layer.weight.numel():,}개")
big = layer(torch.randn(1, 3, 64, 64))
print(
    f"   → 합성곱은 같은 필터를 모든 위치에 다시 쓴다. 입력이 64×64여도 같은 층이 돈다: 출력 {tuple(big.shape)}"
)

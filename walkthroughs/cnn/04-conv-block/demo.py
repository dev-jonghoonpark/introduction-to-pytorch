import torch
from resnet import PlainBlock, conv3x3, make_loaders
from torch import nn

torch.manual_seed(0)

trainloader, _ = make_loaders()
images, _ = next(iter(trainloader))  # 진짜 사진 128장: (128, 3, 32, 32)

print("1) 블록 하나: PlainBlock(3, 16)")
block = PlainBlock(3, 16)
x = images
print(f"   입력                 {tuple(x.shape)}")
for layer in block.conv_block:
    x = layer(x)
    print(f"     {layer.__class__.__name__:<12} →     {tuple(x.shape)}")
out = block(images)
print(f"     마지막 ReLU   →     {tuple(out.shape)}")
print("   → 합성곱 → 배치 정규화 → ReLU 를 두 번 한다. 합성곱 두 층이 블록 하나다")
print()

print("2) 크기를 줄이고 채널을 늘리는 블록: PlainBlock(16, 32, stride=2)")
down = PlainBlock(16, 32, stride=2)
print(f"   입력 {tuple(out.shape)} → 출력 {tuple(down(out).shape)}")
print("   → 첫 합성곱만 stride 2다. 세로와 가로는 절반, 채널은 두 배가 된다")
print()

print("3) 배치 정규화가 하는 일: 채널마다 평균 0, 표준편차 1로 맞춘다")
conv = conv3x3(3, 16)
bn = nn.BatchNorm2d(16)
before = conv(images)
after = bn(before)
print("   채널        합성곱 직후 (평균 / 표준편차)     배치 정규화 뒤 (평균 / 표준편차)")
for c in range(4):
    b, a = before[:, c], after[:, c]
    print(
        f"     {c}            {b.mean():+.3f} / {b.std():.3f}                  {a.mean():+.3f} / {a.std():.3f}"
    )
print("   → 채널 하나의 값 128 × 32 × 32개에서 평균을 빼고 표준편차로 나눈다")
print(
    f"   → 그 뒤 채널마다 배우는 숫자 두 개(곱할 값 γ, 더할 값 β)를 적용한다: 파라미터 {sum(p.numel() for p in bn.parameters())}개 = 16 × 2"
)
print()

print(
    "4) 합성곱 + ReLU 를 20번 쌓으면: 배치 정규화가 없을 때와 있을 때 (가중치는 파이토치 기본 초깃값)"
)
torch.manual_seed(0)
without = [nn.Sequential(conv3x3(3 if i == 0 else 16, 16), nn.ReLU()) for i in range(20)]
torch.manual_seed(0)
with_bn = [
    nn.Sequential(conv3x3(3 if i == 0 else 16, 16), nn.BatchNorm2d(16), nn.ReLU())
    for i in range(20)
]
print("   층      없을 때 출력의 표준편차     있을 때 출력의 표준편차")
a = b = images
with torch.no_grad():
    for i, (la, lb) in enumerate(zip(without, with_bn), start=1):
        a, b = la(a), lb(b)
        if i in (1, 2, 5, 10, 15, 20):
            print(f"   {i:2d}          {a.std():.1e}                  {b.std():.3f}")
print(
    "   → 없으면 층을 지날 때마다 값이 작아져 20층 뒤에는 10억분의 1 수준이다. 신호가 사라지면 기울기도 사라진다"
)
print("   → 있으면 층마다 다시 맞추므로 몇 층을 쌓아도 값의 크기가 유지된다")
print()

print("5) 배치 정규화 앞의 편향은 효과가 없다 (그래서 conv3x3은 bias=False)")
with_bias = nn.Conv2d(3, 16, 3, padding=1, bias=True)
with torch.no_grad():
    with_bias.weight.copy_(conv.weight)
    with_bias.bias.fill_(5.0)  # 모든 채널에 5를 더하는 편향
    raw_diff = (with_bias(images) - conv(images)).abs().max()
    bn_diff = (nn.BatchNorm2d(16)(with_bias(images)) - nn.BatchNorm2d(16)(conv(images))).abs().max()
print(f"   편향 5를 더했을 때 합성곱 출력의 차이    : {raw_diff:.4f}")
print(f"   배치 정규화까지 지난 뒤의 차이          : {bn_diff:.4f}")
print("   → 배치 정규화가 평균을 빼므로 채널 전체에 더한 값은 지워진다. 더하는 역할은 β가 맡는다")
print()

print("6) 블록 하나의 파라미터 수")
for name, module in [
    ("PlainBlock(3, 16)", block),
    ("PlainBlock(16, 16)", PlainBlock(16, 16)),
    ("PlainBlock(16, 32, stride=2)", down),
]:
    print(f"   {name:<30} {sum(p.numel() for p in module.parameters()):>6,}")
print("   → PlainBlock(16, 16): 합성곱 16×16×9 = 2,304개가 둘, 배치 정규화 32개가 둘 = 4,672")

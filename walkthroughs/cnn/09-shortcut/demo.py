import torch
from resnet import ConvNet, PlainBlock, ResidualBlock, conv3x3, make_loaders
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)


def count(module):
    return sum(p.numel() for p in module.parameters())


trainloader, _ = make_loaders()
images = torch.stack([trainloader.dataset[i][0] for i in range(128)])
# 블록에 넣을 특징 맵을 하나 만들어 둔다: (128, 16, 16, 16), ReLU를 지나 0 이상인 값
stem = nn.Sequential(conv3x3(3, 16, stride=2), nn.BatchNorm2d(16), nn.ReLU())
with torch.no_grad():
    x = stem(images)

print("1) ResidualBlock(16, 16): PlainBlock에 덧셈 하나를 더한 것")
torch.manual_seed(1)
plain = PlainBlock(16, 16)
torch.manual_seed(1)
residual = ResidualBlock(16, 16)  # 같은 시드라 conv_block의 가중치가 plain과 똑같다
with torch.no_grad():
    f = residual.conv_block(x)
    out = residual(x)
print(
    f"   입력 x {tuple(x.shape)} → F(x) = conv_block(x) {tuple(f.shape)} → 출력 {tuple(out.shape)}"
)
print(f"   출력과 relu(F(x) + x)의 차이: {(out - torch.relu(f + x)).abs().max():.6f}")
print(
    f"   파라미터 수: PlainBlock {count(plain):,} / ResidualBlock {count(residual):,}  ← 덧셈에는 파라미터가 없다"
)
print()

print("2) 블록이 아무것도 더하지 않을 때: F(x) = 0 으로 만들어 본다")
with torch.no_grad():
    for block in (plain, residual):
        block.conv_block[
            4
        ].weight.zero_()  # 마지막 배치 정규화의 γ를 0으로 → conv_block의 출력이 전부 0
    out_plain, out_residual = plain(x), residual(x)
print(
    f"   PlainBlock   : 출력의 최댓값 {out_plain.max():.4f}                ← relu(0) = 0. 입력이 통째로 사라졌다"
)
print(
    f"   ResidualBlock: 출력과 입력의 차이 {(out_residual - x).abs().max():.4f}            ← relu(0 + x) = x. 입력이 그대로 나온다"
)
print(
    "   → 지름길이 있으면 '입력을 그대로 내보내기'가 가장 쉬운 일이 된다. F(x)는 거기에 더할 차이만 배우면 된다"
)
print(
    "   → PlainBlock이 입력을 그대로 내보내려면 합성곱 두 층의 필터 4,608칸을 정확히 그렇게 맞춰야 한다. 8단계의 34층에는 그것이 쉬운 일이 아니었다"
)
print()

print(
    "3) 학습 전의 블록을 16개 쌓고, 출력이 맨 처음 입력을 얼마나 닮았는지 잰다 (코사인 유사도, 1이면 같은 방향)"
)
flat = nn.functional.normalize(x.flatten(1), dim=1)
between = flat @ flat.T
other = ((between.sum() - between.diag().sum()) / (128 * 127)).item()
print(f"   기준: 서로 다른 사진 두 장의 특징 맵끼리는 평균 {other:.3f}")
print("   블록 수     PlainBlock을 쌓았을 때     ResidualBlock을 쌓았을 때")
hp = hr = x
torch.manual_seed(2)
with torch.no_grad():
    for i in range(1, 17):
        hp, hr = PlainBlock(16, 16)(hp), ResidualBlock(16, 16)(hr)
        if i in (1, 2, 4, 8, 16):
            sp = nn.functional.cosine_similarity(hp.flatten(1), x.flatten(1)).mean()
            sr = nn.functional.cosine_similarity(hr.flatten(1), x.flatten(1)).mean()
            print(f"     {i:2d}              {sp:.3f}                      {sr:.3f}")
print(
    "   → PlainBlock은 하나만 지나도 입력과의 닮음이 '다른 사진' 수준으로 떨어진다. 무작위 필터가 입력을 뒤섞어 버린다"
)
print("   → ResidualBlock은 16개를 지나도 입력이 남아 있다. 블록마다 x를 그대로 더해 주기 때문이다")
print()

print(
    "4) 기울기도 같은 길로 돌아간다: 블록 16개 뒤에 손실을 두고, 맨 앞 블록과 맨 뒤 블록의 기울기 크기를 비교"
)
labels = torch.tensor([trainloader.dataset[i][1] for i in range(128)])
print("   블록 종류        맨 앞 블록의 기울기     맨 뒤 블록의 기울기     앞 / 뒤")
for block in (PlainBlock, ResidualBlock):
    torch.manual_seed(3)
    blocks = nn.Sequential(*[block(16, 16) for _ in range(16)])
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10))
    nn.functional.cross_entropy(head(blocks(x)), labels).backward()
    front = blocks[0].conv_block[0].weight.grad.norm().item()
    back = blocks[-1].conv_block[0].weight.grad.norm().item()
    print(
        f"   {block.__name__:<14}      {front:8.3f}              {back:8.3f}          {front / back:8.1f}"
    )
print(
    "   → 덧셈은 기울기를 양쪽으로 그대로 나눠 준다. 지름길 쪽으로 간 기울기는 합성곱을 거치지 않고 앞 블록에 닿는다"
)
print()

print("5) 아직 안 되는 것: 크기나 채널 수가 바뀌는 블록")
try:
    ResidualBlock(16, 32, stride=2)(x)
except RuntimeError as error:
    print("   ResidualBlock(16, 32, stride=2)(x) → RuntimeError:")
    print(f"     {error}")
print("   → F(x)는 (128, 32, 8, 8)인데 x는 (128, 16, 16, 16)이다. 모양이 달라 더할 수 없다")
try:
    ConvNet(ResidualBlock, [1, 1, 1, 1], width=8)(images)
except RuntimeError:
    print(
        "   ConvNet(ResidualBlock, [1, 1, 1, 1], width=8)(images) → 같은 오류. layer2의 첫 블록에서 멈춘다"
    )
print(
    "   → 5단계의 ConvNet은 묶음이 바뀔 때마다 크기를 절반으로, 채널을 두 배로 한다. 다음 단계에서 지름길도 모양을 맞춘다"
)

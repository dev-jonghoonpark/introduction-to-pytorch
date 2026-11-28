import torch
from resnet import WIDTH, PlainBlock, ResidualBlock, build_model, make_loaders
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)


def count(module):
    return sum(p.numel() for p in module.parameters())


print(f'1) 이름으로 만들기: build_model("resnet18")   (WIDTH = {WIDTH})')
model = build_model("resnet18")
trainloader, _ = make_loaders()
images = torch.stack([trainloader.dataset[i][0] for i in range(64)])
labels = torch.tensor([trainloader.dataset[i][1] for i in range(64)])
print("   부분      블록 수   출력 모양              파라미터")
x = images
with torch.no_grad():
    for name in ("base", "layer1", "layer2", "layer3", "layer4", "head"):
        part = getattr(model, name)
        x = part(x)
        blocks = str(len(part)) if name.startswith("layer") else "-"
        print(f"   {name:<8}    {blocks:<5}   {tuple(x.shape)!s:<20} {count(part):>10,}")
print(f"   합계                                        {count(model):>10,}")
print(
    "   → 채널은 32 → 64 → 128 → 256, 크기는 32 → 16 → 8 → 4. 마지막에 256개의 평균이 점수 10개가 된다"
)
print()

print("2) 이름의 숫자 18은 어디서 오나")
convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
conv3 = [m for m in convs if m.kernel_size == (3, 3)]
conv1 = [m for m in convs if m.kernel_size == (1, 1)]
linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
print(
    f"   3×3 합성곱 {len(conv3)}개 (base 1 + 블록 8개 × 2) + Linear {len(linears)}개 = {len(conv3) + len(linears)}층"
)
print(f"   지름길의 1×1 합성곱 {len(conv1)}개는 세지 않는다. 원래 논문이 그렇게 센다")
print()

print("3) build_model이 아는 이름 네 개")
print("   이름        블록              묶음별 블록 수    파라미터")
for name in ("plain18", "plain34", "resnet18", "resnet34"):
    net = build_model(name)
    block = net.layer1[0].__class__.__name__
    num_blocks = [len(getattr(net, f"layer{i}")) for i in range(1, 5)]
    print(f"   {name:<9}   {block:<14}   {num_blocks!s:<14} {count(net):>11,}")
p18, r18 = build_model("plain18"), build_model("resnet18")
assert isinstance(p18.layer1[0], PlainBlock) and isinstance(r18.layer1[0], ResidualBlock)
print(
    f"   → plain18과 resnet18의 차이는 {count(r18) - count(p18):,}개. 전부 지름길 3개(1×1 합성곱 + 배치 정규화)의 파라미터다. 3×3 합성곱과 Linear는 똑같다"
)
print()

print("4) 폭(width)을 바꾸면")
print("   width     resnet18 파라미터")
for width in (16, 32, 64):
    note = {32: "  ← 이 코드의 기본값 WIDTH", 64: "  ← 원래 ResNet18과 교재"}.get(width, "")
    print(f"    {width:>3}        {count(build_model('resnet18', width)):>11,}{note}")
print(
    "   → 폭이 절반이면 합성곱 한 층의 계산량과 파라미터가 4분의 1이다. GPU 없이도 끝까지 돌 수 있게 32로 잡았다"
)
print()

print("5) 학습이 되는지 짧게 확인: 사진 64장 한 묶음으로 5번 갱신")
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()
for step in range(1, 6):
    optimizer.zero_grad()
    loss = criterion(model(images), labels)
    loss.backward()
    optimizer.step()
    print(f"   {step}번째: 손실 {loss.item():.3f}")
print(
    "   → 같은 64장을 반복해서 본 것이라 빠르게 내려간다. 순전파, 역전파, 갱신이 18층 전체에서 이어진다는 확인이다"
)

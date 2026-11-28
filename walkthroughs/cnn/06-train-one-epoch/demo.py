import torch
from resnet import CLASSES, ConvNet, PlainBlock, make_loaders, train_one_epoch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_TRAIN, EPOCHS = 3000, 4
print(
    f"※ demo는 1분 안에 끝나도록 학습용 50,000장 가운데 앞의 {N_TRAIN:,}장만 쓰고 {EPOCHS}에폭만 돈다."
)
print(
    "   모델도 5단계의 작은 것이다: ConvNet(PlainBlock, [1, 1, 1, 1], width=8), 10층, 파라미터 75,090개"
)
print()

full_train, _ = make_loaders()
xs, ys = zip(*[full_train.dataset[i] for i in range(N_TRAIN)])
trainset = TensorDataset(torch.stack(xs), torch.tensor(ys))
loader = DataLoader(trainset, batch_size=128, shuffle=True)

model = ConvNet(PlainBlock, [1, 1, 1, 1], width=8).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("1) 한 걸음을 손으로: 배치 하나로 손실 → 기울기 → 가중치 수정")
images, labels = next(iter(loader))
first_conv = model.base[0].weight
before = first_conv.detach().clone()
model.train()
loss = criterion(model(images), labels)
print(f"   손실: {loss.item():.4f}  ← 학습 전이라 ln(10) = 2.303 근처")
optimizer.zero_grad()
loss.backward()
print(
    f"   backward() 뒤 첫 합성곱 필터의 기울기 모양 {tuple(first_conv.grad.shape)}, 크기 {first_conv.grad.norm():.4f}"
)
optimizer.step()
print(f"   step() 뒤 첫 합성곱 필터가 바뀐 양의 최댓값: {(first_conv - before).abs().max():.6f}")
with torch.no_grad():
    again = criterion(model(images), labels)
print(f"   같은 배치의 손실: {loss.item():.4f} → {again.item():.4f}")
print("   → 2단계에서 손으로 넣던 필터 값을 이제 기울기가 고친다")
print()

print(
    f"2) train_one_epoch 을 {EPOCHS}번: 한 에폭 = 배치 {len(loader)}개 = 가중치 수정 {len(loader)}번"
)
print("   에폭   평균 손실")
for epoch in range(1, EPOCHS + 1):
    mean_loss = train_one_epoch(model, loader, criterion, optimizer, device)
    print(f"    {epoch}      {mean_loss:.3f}")
print("   → 손실이 에폭마다 줄어든다. 필터들이 분류에 쓸모 있는 쪽으로 바뀌고 있다")
print()

print("3) 학습에 쓴 사진 128장을 다시 넣어 보면")
model.eval()
with torch.no_grad():
    predicted = model(images).argmax(dim=1)
hit = (predicted == labels).sum().item()
print(f"   맞힌 것: 128장 가운데 {hit}장 ({hit / 128:.1%})  ← 학습 전에는 찍는 수준(10%)이었다")
counts = torch.bincount(predicted, minlength=10)
print("   예측한 클래스의 분포: " + ", ".join(f"{n} {c}" for n, c in zip(CLASSES, counts.tolist())))
print("   → 한 클래스로 쏠리지 않고 여러 클래스로 나뉜다")
print("   → 이것은 학습에 쓴 사진이다. 처음 보는 사진을 얼마나 맞히는지는 다음 단계에서 잰다")

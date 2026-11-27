"""6.2 AlexNet으로 CIFAR-10 분류

AlexNet 구조(합성곱 5층 + 완전 연결 3층)를 32x32 이미지에 맞게 줄여서 CIFAR-10을 분류한다.
데이터 준비 → 모델 정의 → 학습 → 가중치 저장/불러오기 → 평가의 전체 흐름을 보여준다.

실행: uv run python ch06_cnn/02_alexnet_cifar10.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.utils import make_grid

from ptintro import DATA_DIR, MODEL_DIR, epochs, get_device, save_fig, set_seed, subset

CHAPTER = "ch06"
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
BATCH_SIZE = 128  # 교재는 32. 에폭당 시간을 줄이려고 키웠다.
EPOCHS = epochs(5)  # 교재는 50 에폭. CPU에서도 부담 없게 줄였다(2 에폭에 정확도 약 62%).

set_seed(0)
device = get_device()
print(f"사용 장치: {device}")

# %%
# 데이터: 0~1 텐서로 바꾼 뒤 채널별로 (x - 0.5) / 0.5 정규화해 -1~1 범위로 맞춘다.
transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)
trainset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform)
trainset, testset = subset(trainset, 2000), subset(testset, 1000)  # QUICK 모드에서만 줄어든다

trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)
print(f"학습 {len(trainset):,}장, 평가 {len(testset):,}장")

# %%
# 배치 하나를 꺼내 크기를 확인하고 이미지로 저장한다.
images, labels = next(iter(trainloader))
print(f"배치 크기: {tuple(images.shape)}")  # (배치, 채널 3, 32, 32)

grid = make_grid(images[:32], nrow=8) * 0.5 + 0.5  # 정규화를 되돌려 0~1로
plt.figure(figsize=(10, 5))
plt.imshow(grid.permute(1, 2, 0).numpy())  # (C, H, W) → (H, W, C), 텐서는 넘파이로 바꿔 넘긴다
plt.axis("off")
save_fig(CHAPTER, "cifar10_samples")


# %%
# 모델: 원래 AlexNet은 224x224 입력에 11x11 커널을 쓰지만, 32x32에 맞게 3x3 커널로 줄였다.
# Conv→ReLU→MaxPool → Conv→ReLU→MaxPool → Conv→ReLU → Conv→ReLU → Conv→ReLU→MaxPool → FC 3층
class AlexNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3), nn.ReLU(),  # 32 → 30
            nn.MaxPool2d(2, 2),  # 30 → 15
            nn.Conv2d(64, 192, 3, padding=1), nn.ReLU(),  # 15 유지
            nn.MaxPool2d(2, 2),  # 15 → 7
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 1), nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 7 → 3
        )  # fmt: skip
        self.classifier = nn.Sequential(
            nn.Flatten(),  # (256, 3, 3) → 2304
            nn.Dropout(0.5),
            nn.Linear(256 * 3 * 3, 1024), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, num_classes),
        )  # fmt: skip

    def forward(self, x):
        return self.classifier(self.features(x))


model = AlexNet().to(device)
print(model)
print(f"특징 추출부 출력 크기: {tuple(model.features(images[:1].to(device)).shape)}")
print(f"파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# %%
# 학습: CrossEntropyLoss가 소프트맥스를 포함하므로 모델 출력에는 활성화 함수를 붙이지 않는다.
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
for epoch in range(EPOCHS):
    model.train()  # 드롭아웃을 켠다
    running_loss = 0.0
    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    losses.append(running_loss / len(trainloader))
    print(f"[{epoch + 1:2d}/{EPOCHS}] 학습 손실: {losses[-1]:.3f}")

plt.plot(range(1, EPOCHS + 1), losses, marker="o")
plt.title("AlexNet training loss")
plt.xlabel("epoch")
save_fig(CHAPTER, "alexnet_loss")

# %%
# 저장과 불러오기: 가중치(state_dict)만 저장하고, 같은 구조의 모델을 새로 만들어 거기에 채운다.
MODEL_DIR.mkdir(parents=True, exist_ok=True)
path = MODEL_DIR / "cifar_alexnet.pth"
torch.save(model.state_dict(), path)

model = AlexNet().to(device)
model.load_state_dict(torch.load(path, weights_only=True))

# %%
# 평가: 드롭아웃을 끄고(eval), 기울기 계산 없이 평가 데이터 전체의 정확도를 구한다.
model.eval()
correct = torch.zeros(10)
total = torch.zeros(10)
with torch.no_grad():
    for inputs, targets in testloader:
        predicted = model(inputs.to(device)).argmax(dim=1).cpu()
        total += torch.bincount(targets, minlength=10)
        correct += torch.bincount(targets[predicted == targets], minlength=10)

print(f"평가 정확도: {100 * correct.sum() / total.sum():.2f}%")
for name, c, t in zip(CLASSES, correct, total):
    print(f"  {name:<5} {100 * c / t:5.1f}%")

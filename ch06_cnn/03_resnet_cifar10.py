"""6.3 ResNet으로 CIFAR-10 분류

입력을 출력에 그대로 더해 주는 지름길(skip connection)을 가진 Residual Block을 직접 구현하고,
이를 쌓아 만든 ResNet18로 CIFAR-10을 분류한다. 6.2의 AlexNet과 같은 조건에서 정확도를 비교해 본다.

실행: uv run python ch06_cnn/03_resnet_cifar10.py
"""

# %%
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import DATA_DIR, MODEL_DIR, epochs, get_device, save_fig, set_seed, subset

CHAPTER = "ch06"
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
BATCH_SIZE = 128  # 교재는 32. 에폭당 시간을 줄이려고 키웠다.
# 교재는 10 에폭. ResNet18은 에폭당 시간이 길어 절반으로 줄였다.
# GPU(CUDA/MPS)가 없으면 CPU에서 에폭당 수십 분이 걸리므로 QUICK=1로 흐름만 확인하는 편이 낫다.
EPOCHS = epochs(5)

set_seed(0)
device = get_device()
print(f"사용 장치: {device}")

# %%
# 데이터 (6.2와 동일)
transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)
trainset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform)
trainset, testset = subset(trainset, 1000), subset(testset, 500)  # QUICK 모드에서만 줄어든다

trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False)
print(f"학습 {len(trainset):,}장, 평가 {len(testset):,}장")


# %%
# Residual Block: out = ReLU(F(x) + x)
# 층이 학습할 대상이 "출력 전체"가 아니라 "입력과의 차이 F(x)"가 되고,
# 덧셈 경로로 기울기가 그대로 흘러 깊은 신경망도 학습이 잘 된다.
class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        # F(x): Conv-BN-ReLU-Conv-BN. 바로 뒤에 배치 정규화가 오므로 합성곱의 편향은 뺀다.
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        # 지름길: 크기나 채널 수가 바뀌면 x를 그대로 더할 수 없으므로 1x1 합성곱으로 모양을 맞춘다.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return F.relu(self.conv_block(x) + self.shortcut(x))


# 블록 하나의 입출력 크기 확인
x = torch.randn(1, 64, 32, 32)
print(f"블록(64→64, stride 1):  {tuple(x.shape)} → {tuple(ResidualBlock(64, 64)(x).shape)}")
print(f"블록(64→128, stride 2): {tuple(x.shape)} → {tuple(ResidualBlock(64, 128, 2)(x).shape)}")


# %%
# ResNet: 블록 묶음(layer) 4개를 지나며 채널은 64→128→256→512로 늘고 크기는 32→16→8→4로 준다.
# ImageNet용 원본과 달리 첫 합성곱을 3x3, stride 1로 두어 작은 이미지를 초반에 줄이지 않는다.
class ResNet(nn.Module):
    def __init__(self, num_blocks: list[int], num_classes: int = 10):
        super().__init__()
        self.in_channels = 64
        self.base = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.layer1 = self._make_layer(64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(512, num_blocks[3], stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)  # 전역 평균 풀링: (512, 4, 4) → (512, 1, 1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        # 묶음의 첫 블록만 stride로 크기를 줄이고 나머지는 크기를 유지한다.
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.base(x)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = self.gap(out).flatten(1)
        return self.fc(out)


def build_resnet(name: str) -> ResNet:
    blocks = {"resnet18": [2, 2, 2, 2], "resnet34": [3, 4, 6, 3]}  # layer별 블록 수
    return ResNet(blocks[name])


model = build_resnet("resnet18").to(device)
print(f"ResNet18 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

# %%
# 학습
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
for epoch in range(EPOCHS):
    model.train()  # 배치 정규화가 배치 통계를 쓰도록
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
plt.title("ResNet18 training loss")
plt.xlabel("epoch")
save_fig(CHAPTER, "resnet_loss")

# %%
# 저장과 불러오기
MODEL_DIR.mkdir(parents=True, exist_ok=True)
path = MODEL_DIR / "cifar_resnet.pth"
torch.save(model.state_dict(), path)

model = build_resnet("resnet18").to(device)
model.load_state_dict(torch.load(path, weights_only=True))

# %%
# 평가: eval()을 빼먹으면 배치 정규화가 평가 배치의 통계를 써서 결과가 달라진다.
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

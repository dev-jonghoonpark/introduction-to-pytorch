"""6.3 ResNet으로 CIFAR-10 분류

입력을 출력에 그대로 더해 주는 지름길(skip connection)을 가진 Residual Block을 직접 구현하고,
이를 쌓아 만든 ResNet18로 CIFAR-10을 분류한다. 지름길만 뺀 PlainBlock도 함께 두어
같은 구조에서 지름길이 있을 때와 없을 때를 비교할 수 있게 했다.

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

from ptintro import (
    DATA_DIR,
    MODEL_DIR,
    epochs,
    get_device,
    save_fig,
    set_seed,
    subset,
)

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
BATCH_SIZE = 128  # 교재는 32. 에폭당 시간을 줄이려고 키웠다.
LEARNING_RATE = 1e-3
WIDTH = 32  # 첫 묶음의 채널 수. 원래 ResNet18과 교재는 64. CPU에서도 돌 수 있게 절반으로 줄였다.
MODEL_PATH = MODEL_DIR / "cifar_resnet.pth"


# %%
# 데이터
def make_loaders() -> tuple[DataLoader, DataLoader]:
    """CIFAR-10 학습용/평가용 DataLoader. 이미지 한 장은 (3, 32, 32) 텐서다."""
    # 0~255 정수를 0~1 실수로 바꾼 뒤 채널별로 (x - 0.5) / 0.5 정규화해 -1~1 범위로 맞춘다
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
    return trainloader, testloader


# %%
# 부품
def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """3x3 합성곱. padding=1이라 stride가 1이면 크기가 그대로이고 2면 절반이 된다."""
    # 이 합성곱 뒤에는 항상 배치 정규화가 오므로 편향은 뺀다
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)


def classifier_head(in_channels: int, num_classes: int = 10) -> nn.Sequential:
    """특징 맵 (C, H, W) → 전역 평균 풀링 (C,) → 클래스별 점수 (num_classes,)"""
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1),  # 채널마다 H×W개 값을 평균 하나로 줄인다
        nn.Flatten(),
        nn.Linear(in_channels, num_classes),
    )


# %%
# 블록
class PlainBlock(nn.Module):
    """Conv-BN-ReLU-Conv-BN-ReLU. 지름길이 없는 블록이다."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        # 첫 합성곱만 stride로 크기를 줄이고 채널 수를 바꾼다
        self.conv_block = nn.Sequential(
            conv3x3(in_channels, out_channels, stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            conv3x3(out_channels, out_channels),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return F.relu(self.conv_block(x))


# %%
# 신경망: 블록 묶음(layer) 4개를 지나며 채널은 width의 1→2→4→8배로 늘고 크기는 32→16→8→4로 준다.
# ImageNet용 원본과 달리 첫 합성곱을 3x3, stride 1로 두어 작은 이미지를 초반에 줄이지 않는다.
class ConvNet(nn.Module):
    """block을 쌓아 만든 분류기. 어떤 block을 몇 개씩 쌓는지로 종류가 정해진다."""

    def __init__(self, block, num_blocks: list[int], width: int = 64, num_classes: int = 10):
        super().__init__()
        self.in_channels = width
        self.base = nn.Sequential(conv3x3(3, width), nn.BatchNorm2d(width), nn.ReLU())
        self.layer1 = self._make_layer(block, width, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, width * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, width * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, width * 8, num_blocks[3], stride=2)
        self.head = classifier_head(width * 8, num_classes)

    def _make_layer(self, block, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        # 묶음의 첫 블록만 stride로 크기를 줄이고 나머지는 크기를 유지한다
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.base(x)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.head(out)


# %%
# 학습과 평가
def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    """학습 데이터를 한 바퀴 돌며 가중치를 고치고 평균 손실을 돌려준다."""
    model.train()  # 배치 정규화가 배치의 평균과 분산을 쓰도록
    running_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    """클래스별 (맞힌 장수, 전체 장수)를 돌려준다. 정확도는 correct.sum() / total.sum()."""
    model.eval()  # 빼먹으면 배치 정규화가 평가 배치의 통계를 써서 결과가 달라진다
    correct = torch.zeros(len(CLASSES))
    total = torch.zeros(len(CLASSES))
    for inputs, targets in loader:
        predicted = model(inputs.to(device)).argmax(dim=1).cpu()
        total += torch.bincount(targets, minlength=len(CLASSES))
        correct += torch.bincount(targets[predicted == targets], minlength=len(CLASSES))
    return correct, total


def fit(model, trainloader, testloader, num_epochs: int, device) -> tuple[list, list]:
    """num_epochs만큼 학습하며 에폭별 (학습 손실, 평가 정확도 %)를 기록한다."""
    # CrossEntropyLoss가 소프트맥스를 포함하므로 모델 출력에는 활성화 함수를 붙이지 않는다
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses, accuracies = [], []
    for epoch in range(1, num_epochs + 1):
        losses.append(train_one_epoch(model, trainloader, criterion, optimizer, device))
        correct, total = evaluate(model, testloader, device)
        accuracies.append((100 * correct.sum() / total.sum()).item())
        print(
            f"[{epoch:2d}/{num_epochs}] 학습 손실 {losses[-1]:.3f} | 평가 정확도 {accuracies[-1]:5.2f}%"
        )
    return losses, accuracies


# %%
# Residual Block: out = ReLU(F(x) + x)
# 층이 학습할 대상이 "출력 전체"가 아니라 "입력과의 차이 F(x)"가 되고,
# 덧셈 경로로 기울기가 그대로 흘러 깊은 신경망도 학습이 잘 된다.
class ResidualBlock(PlainBlock):
    """PlainBlock의 마지막 ReLU 앞에서 입력 x를 더한다. conv_block은 PlainBlock의 것을 그대로 쓴다."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(in_channels, out_channels, stride)
        self.shortcut = nn.Identity()
        # 크기나 채널 수가 바뀌면 x를 그대로 더할 수 없으므로 1x1 합성곱으로 모양을 맞춘다
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return F.relu(self.conv_block(x) + self.shortcut(x))


def build_model(name: str, width: int = WIDTH) -> ConvNet:
    """이름으로 모델을 만든다. 숫자는 가중치가 있는 층(합성곱과 완전 연결)의 개수다."""
    configs = {
        "plain18": (PlainBlock, [2, 2, 2, 2]),
        "plain34": (PlainBlock, [3, 4, 6, 3]),
        "resnet18": (ResidualBlock, [2, 2, 2, 2]),
        "resnet34": (ResidualBlock, [3, 4, 6, 3]),
    }
    block, num_blocks = configs[name]
    return ConvNet(block, num_blocks, width)


# %%
# 저장과 불러오기: 가중치(state_dict)만 저장하고, 같은 구조의 모델을 새로 만들어 거기에 채운다
def save_model(model) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)


def load_model(name: str, device: torch.device) -> ConvNet:
    """저장해 둔 가중치로 모델을 만든다. name은 저장할 때와 같아야 한다."""
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    return model


# %%
# 결과를 그림으로
def plot_history(losses: list[float], accuracies: list[float]) -> None:
    """에폭별 학습 손실과 평가 정확도를 나란히 그린다."""
    xs = range(1, len(losses) + 1)
    _, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
    left.plot(xs, losses, marker="o")
    left.set(title="training loss", xlabel="epoch")
    right.plot(xs, accuracies, marker="o", color="tab:orange")
    right.set(title="test accuracy (%)", xlabel="epoch")
    save_fig("ch06", "resnet_history")


@torch.no_grad()
def plot_predictions(model, loader, device, n: int = 24) -> None:
    """평가 이미지 앞의 n장에 예측을 적는다. 맞으면 초록, 틀리면 빨강(괄호 안이 정답)."""
    model.eval()
    inputs, targets = next(iter(loader))
    predicted = model(inputs[:n].to(device)).argmax(dim=1).cpu()
    _, axes = plt.subplots(n // 8, 8, figsize=(10, 1.5 * (n // 8)))
    for ax, image, p, t in zip(axes.flat, inputs, predicted, targets):
        ax.imshow((image * 0.5 + 0.5).permute(1, 2, 0).numpy())  # 정규화를 되돌려 0~1로
        hit = p == t
        title = CLASSES[p] if hit else f"{CLASSES[p]} ({CLASSES[t]})"
        ax.set_title(title, fontsize=8, color="green" if hit else "red")
        ax.axis("off")
    save_fig("ch06", "resnet_predictions")


# %%
def main():
    set_seed(0)
    device = get_device()
    print(f"사용 장치: {device}")

    trainloader, testloader = make_loaders()
    print(f"학습 {len(trainloader.dataset):,}장, 평가 {len(testloader.dataset):,}장")

    model = build_model("resnet18").to(device)
    print(f"ResNet18 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")

    # 교재와 같은 10 에폭. WIDTH=32일 때 CPU(스레드 5개)에서 에폭당 8분 안팎이 걸린다.
    # 흐름만 확인하려면 QUICK=1로 돌린다(학습 1,000장, 1 에폭).
    losses, accuracies = fit(model, trainloader, testloader, epochs(10, quick=1), device)
    save_model(model)
    plot_history(losses, accuracies)

    # 저장한 가중치를 새 모델에 불러와 클래스별 정확도를 잰다
    model = load_model("resnet18", device)
    correct, total = evaluate(model, testloader, device)
    print(f"평가 정확도: {100 * correct.sum() / total.sum():.2f}%")
    for name, c, t in zip(CLASSES, correct, total):
        print(f"  {name:<5} {100 * c / t:5.1f}%")
    plot_predictions(model, testloader, device)


if __name__ == "__main__":
    main()

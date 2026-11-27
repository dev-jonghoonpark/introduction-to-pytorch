"""9장 예제가 함께 쓰는 CIFAR-10 데이터 로더, 모델(작은 CNN, ResNet-18), 학습/평가 루프.

9장의 여러 기법(조기 종료, 교란 라벨, 라벨 스무딩, 전이 학습, 프리징)은
"같은 데이터와 같은 모델에서 한 가지만 바꾼다"는 구조라서 공통 부분을 여기에 모았다.
각 예제 파일에는 그 기법의 핵심만 남는다.

과적합이 빨리 드러나도록 기본값은 학습 데이터 50,000장 중 10,000장만 쓴다.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models
from torchvision.transforms import v2

from ptintro import DATA_DIR, QUICK, subset

CHAPTER = "ch09"
CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

# 교재와 같은 정규화: [0, 1] 픽셀을 [-1, 1]로 옮긴다.
MEAN, STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def basic_transform(size: int | None = None) -> v2.Compose:
    """증식 없이 텐서 변환과 정규화만 하는 전처리. ``size`` 를 주면 그 크기로 키운다."""
    steps: list = [v2.ToImage()]
    if size is not None:
        steps.append(v2.Resize(size, antialias=True))
    steps += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(steps)


def cifar10_loaders(
    train_n: int = 10_000,
    val_n: int = 0,
    batch_size: int = 128,
    train_transform: Callable | None = None,
    eval_transform: Callable | None = None,
    test_n: int | None = None,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    """CIFAR-10의 (학습, 검증, 평가) 데이터 로더를 돌려준다. ``val_n=0`` 이면 검증은 None.

    학습 데이터 50,000장을 무작위로 섞어 앞의 ``train_n`` 장을 학습용, 그다음 ``val_n`` 장을
    검증용으로 쓴다. ``test_n`` 을 주면 평가 데이터 10,000장 중 앞의 ``test_n`` 장만 쓴다.
    QUICK 모드에서는 모두 512장 이하로 줄인다.
    """
    train_transform = train_transform or basic_transform()
    eval_transform = eval_transform or basic_transform()
    if QUICK:
        train_n, val_n = min(train_n, 512), min(val_n, 512)

    # 같은 원본을 전처리만 달리해 두 번 연다(검증 데이터에는 증식을 적용하지 않기 위해).
    train_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_transform)
    val_full = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_transform)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_transform)
    if test_n is not None:
        test_set = Subset(test_set, range(test_n))
    test_set = subset(test_set)

    perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed)).tolist()
    train_set = Subset(train_full, perm[:train_n])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = None
    if val_n > 0:
        val_set = Subset(val_full, perm[train_n : train_n + val_n])
        val_loader = DataLoader(val_set, batch_size=256)
    test_loader = DataLoader(test_set, batch_size=256)
    return train_loader, val_loader, test_loader


def make_cnn(num_classes: int = 10, dropout: float = 0.5) -> nn.Module:
    """CPU에서도 몇 분 안에 학습되는 작은 CNN (합성곱 3층 + FC 2층, 파라미터 약 62만 개).

    교재는 이 자리에 ResNet-18을 썼다. 기법의 효과를 비교하는 데는 작은 모델로 충분하고,
    GPU가 있다면 ``make_resnet18(dropout=0.5)`` 로 바꿔 교재와 같은 모델로 돌려 볼 수 있다.
    """

    def block(in_channels: int, out_channels: int) -> list[nn.Module]:
        return [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 가로세로를 절반으로
        ]

    return nn.Sequential(
        *block(3, 32),  # 32x32 → 16x16
        *block(32, 64),  # 16x16 → 8x8
        *block(64, 128),  # 8x8 → 4x4
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Linear(256, num_classes),
    )


def make_resnet18(
    num_classes: int = 10,
    weights: models.ResNet18_Weights | None = None,
    dropout: float = 0.0,
    small_input: bool = True,
) -> nn.Module:
    """torchvision ResNet-18을 CIFAR-10에 맞게 고친다.

    - ``small_input=True``: 32x32 입력에 맞춰 첫 합성곱(7x7, stride 2)을 3x3, stride 1로 바꾼다.
      이 층은 새로 만든 것이라 사전 학습 가중치를 써도 무작위 값에서 시작한다(교재와 같은 방식).
    - 마지막 FC를 ``num_classes`` 개 출력으로 바꾼다. ``dropout`` 을 주면 그 앞에 드롭아웃을 넣는다.
    """
    model = models.resnet18(weights=weights)
    if small_input:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    fc = nn.Linear(model.fc.in_features, num_classes)
    model.fc = nn.Sequential(nn.Dropout(dropout), fc) if dropout > 0 else fc
    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    label_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> float:
    """한 에폭 학습하고 평균 학습 손실을 돌려준다.

    ``label_fn`` 을 주면 손실을 계산하기 직전에 라벨을 바꾼다(교란 라벨에서 사용).
    """
    model.train()
    total_loss, n = 0.0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if label_fn is not None:
            labels = label_fn(labels)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(inputs)
        n += len(inputs)
    return total_loss / n


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """(평균 교차 엔트로피 손실, 정확도 %)를 돌려준다.

    학습에 어떤 손실 함수를 썼든 평가는 늘 일반 교차 엔트로피로 해서 서로 비교할 수 있게 한다.
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        total_loss += nn.functional.cross_entropy(outputs, labels, reduction="sum").item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        n += len(inputs)
    return total_loss / n, 100 * correct / n


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    n_epochs: int,
    label_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, list[float]]:
    """``n_epochs`` 만큼 학습하면서 에폭마다 평가 손실과 정확도를 기록한다."""
    history: dict[str, list[float]] = {"train_loss": [], "test_loss": [], "test_acc": []}
    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, label_fn)
        test_loss, test_acc = evaluate(model, test_loader, device)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        print(
            f"  [{epoch:2d}/{n_epochs}] 학습 손실 {train_loss:.3f} | "
            f"평가 손실 {test_loss:.3f} | 평가 정확도 {test_acc:.2f}%"
        )
    return history


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(학습되는 파라미터 수, 전체 파라미터 수)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total

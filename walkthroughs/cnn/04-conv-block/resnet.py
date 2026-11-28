"""6.3 ResNet으로 CIFAR-10 분류

입력을 출력에 그대로 더해 주는 지름길(skip connection)을 가진 Residual Block을 직접 구현하고,
이를 쌓아 만든 ResNet18로 CIFAR-10을 분류한다. 지름길만 뺀 PlainBlock도 함께 두어
같은 구조에서 지름길이 있을 때와 없을 때를 비교할 수 있게 했다.

실행: uv run python ch06_cnn/03_resnet_cifar10.py
"""

# %%
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import (
    DATA_DIR,
    subset,
)

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
BATCH_SIZE = 128  # 교재는 32. 에폭당 시간을 줄이려고 키웠다.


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

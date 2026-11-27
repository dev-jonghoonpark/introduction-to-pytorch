"""10.2 차원 축소 기법 - t-SNE와 PCA

학습된 모델이 이미지를 어떤 특징 벡터로 바꾸는지를 2차원 산점도로 확인한다.
작은 CNN을 CIFAR-10으로 짧게 학습한 뒤, 분류기(fc) 직전의 128차원 특징을 뽑아
PCA와 t-SNE로 2차원에 그린다. 원본 픽셀을 그대로 축소한 그림과 나란히 놓아 비교한다.

실행: uv run python ch10_visualization/02_tsne_pca.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import DATA_DIR, QUICK, epochs, get_device, save_fig, set_seed, subset

CHAPTER = "ch10"
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
EPOCHS = epochs(3)  # 군집이 드러날 정도로만 짧게 학습한다
N_POINTS = 500 if QUICK else 3000  # 시각화에 쓸 평가 이미지 수 (t-SNE는 점이 많으면 느리다)

set_seed(0)
device = get_device()
print(f"사용 장치: {device}")

# %%
# 데이터
transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)
trainset = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform)
trainset = subset(trainset, 2000)  # QUICK 모드에서만 줄어든다
testset = Subset(testset, range(N_POINTS))

trainloader = DataLoader(trainset, batch_size=128, shuffle=True)
testloader = DataLoader(testset, batch_size=256, shuffle=False)


# %%
# 모델: 교재는 미리 학습해 둔 ResNet18 가중치를 불러오지만,
# 여기서는 스크립트 하나로 끝나도록 작은 CNN을 직접 짧게 학습한다.
def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), nn.MaxPool2d(2),  # 32 → 16
            conv_block(32, 64), nn.MaxPool2d(2),  # 16 → 8
            conv_block(64, 128),
            nn.AdaptiveAvgPool2d(1),  # (128, 8, 8) → (128, 1, 1)
            nn.Flatten(),
        )  # fmt: skip
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.fc(self.features(x))


model = SmallCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"[{epoch + 1}/{EPOCHS}] 학습 손실: {running_loss / len(trainloader):.3f}")

# %%
# 특징 추출: 마지막 분류 층(fc)을 nn.Identity()로 바꾸면 모델 출력이 곧 fc 직전의 특징 벡터가 된다.
# (교재는 Identity 클래스를 직접 만들었지만 지금은 nn.Identity가 내장돼 있다.)
classifier = model.fc
model.fc = nn.Identity()

model.eval()
pixels, deep_features, logits, actual = [], [], [], []
with torch.no_grad():
    for inputs, targets in testloader:
        features = model(inputs.to(device))  # (배치, 128)
        deep_features.append(features.cpu())
        logits.append(classifier(features).cpu())
        pixels.append(inputs.flatten(1))  # 비교용: 픽셀 그대로 (배치, 3072)
        actual.append(targets)

pixels = torch.cat(pixels).numpy()
deep_features = torch.cat(deep_features).numpy()
actual = torch.cat(actual).numpy()
accuracy = (torch.cat(logits).argmax(dim=1).numpy() == actual).mean()
print(f"평가 이미지 {len(actual):,}장, 정확도 {accuracy:.2%}")
print(f"픽셀 벡터 {pixels.shape}, 특징 벡터 {deep_features.shape}")


# %%
def scatter_by_class(ax, points: np.ndarray, title: str) -> None:
    """2차원 점들을 클래스별로 색을 달리해 그린다."""
    for i, name in enumerate(CLASSES):
        idx = actual == i
        ax.scatter(points[idx, 0], points[idx, 1], marker=".", s=12, color=f"C{i}", label=name)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


# %%
# PCA: 분산이 가장 큰 방향(주성분) 2개로 선형 투영한다. 빠르고 결과가 항상 같다.
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
for ax, data, name in [(axes[0], pixels, "raw pixels"), (axes[1], deep_features, "CNN features")]:
    pca = PCA(n_components=2)
    points = pca.fit_transform(data)
    ratio = pca.explained_variance_ratio_  # 주성분 2개가 전체 분산 중 얼마를 설명하는지
    print(f"PCA ({name}): 설명된 분산 비율 {ratio.round(3)} → 합 {ratio.sum():.3f}")
    scatter_by_class(ax, points, f"PCA of {name} ({ratio.sum():.0%} variance)")
axes[1].legend(markerscale=3)
plt.tight_layout()
save_fig(CHAPTER, "pca")

# %%
# t-SNE: 가까운 점끼리는 가깝게 유지되도록 비선형으로 배치한다. 군집 구조가 잘 드러나지만
# 느리고, 군집 사이의 거리나 군집의 크기에는 의미가 없으며 perplexity·시드에 따라 모양이 달라진다.
fig, axes = plt.subplots(1, 2, figsize=(14, 7))
for ax, data, name in [(axes[0], pixels, "raw pixels"), (axes[1], deep_features, "CNN features")]:
    tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=0)
    points = tsne.fit_transform(data)
    print(f"t-SNE ({name}): {data.shape} → {points.shape}, KL 발산 {tsne.kl_divergence_:.3f}")
    scatter_by_class(ax, points, f"t-SNE of {name}")
axes[1].legend(markerscale=3)
plt.tight_layout()
save_fig(CHAPTER, "tsne")

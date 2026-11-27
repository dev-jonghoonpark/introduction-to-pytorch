import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from deep_kmeans import load_data, to_tensor_images
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import DATA_DIR

torch.manual_seed(0)
device = torch.device("cpu")

print("1) MNIST 원본은 어떻게 들어 있나")
raw = datasets.MNIST(DATA_DIR, train=True).data
print(
    f"   trainset.data    : {tuple(raw.shape)}  dtype={raw.dtype}  값 {raw.min().item()}~{raw.max().item()}"
)
x = to_tensor_images(raw[:4])
print(
    f"   to_tensor_images : {tuple(x.shape)}  dtype={x.dtype}  값 {x.min().item():.1f}~{x.max().item():.1f}"
)
print("   → 채널 축(1)을 끼워 넣고 255로 나눠 합성곱 층이 받는 (N, 1, 28, 28) 실수 텐서로 바꾼다")
print()

print("2) load_data: 전체를 텐서 하나로")
train_x, test_x, test_y = load_data(device)
print(f"   train_x : {tuple(train_x.shape)}  {train_x.dtype}  {train_x.numel() * 4 / 2**20:.0f} MB")
print(f"   test_x  : {tuple(test_x.shape)}")
print(f"   test_y  : {test_y.shape}  {test_y.dtype}  앞 10개 {test_y[:10].tolist()}")
print("   → 학습 라벨은 돌려주지 않는다. 라벨은 마지막에 테스트 세트로 채점할 때만 쓴다")
print()

print("3) 미니배치는 인덱싱으로 꺼낸다")
batches = torch.randperm(len(train_x)).split(128)
print(f"   randperm(60000).split(128) → 배치 {len(batches)}개, 마지막 배치 {len(batches[-1])}장")
print(f"   train_x[batches[0]] : {tuple(train_x[batches[0]].shape)}")
print()

print("4) 한 에폭 분량의 배치를 꺼내는 데 걸리는 시간 (이 컴퓨터, CPU)")
start = time.perf_counter()
for idx in batches:
    train_x[idx]
t_tensor = time.perf_counter() - start

loader = DataLoader(
    datasets.MNIST(
        DATA_DIR,
        train=True,
        transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
    ),
    batch_size=128,
    shuffle=True,
)
start = time.perf_counter()
for _ in loader:
    pass
t_loader = time.perf_counter() - start
print(f"   {t_tensor:6.2f}초  ← 텐서 인덱싱")
print(f"   {t_loader:6.2f}초  ← Dataset + DataLoader ({t_loader / t_tensor:.0f}배)")
print("   → 30 에폭을 돌면 이 차이가 30번 쌓인다 (시간은 실행할 때마다 조금씩 다르다)")
print()

print("5) 테스트 이미지 앞 10장")
fig, axes = plt.subplots(1, 10, figsize=(8, 1.2))
for ax, img, label in zip(axes, test_x[:10], test_y[:10]):
    ax.imshow(img[0], cmap="gray")
    ax.set_title(int(label), fontsize=9)
    ax.axis("off")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "digits.png", dpi=100, bbox_inches="tight")
print("[[image:digits]]")

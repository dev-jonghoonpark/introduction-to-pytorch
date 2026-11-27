import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from pseudo_labeling import TRAIN_PER_CLASS, VAL_PER_CLASS, load_data

from ptintro import set_seed

set_seed(0)  # 완성본의 main() 도 시드 0으로 나눈다. 그래서 여기서 보는 200장이 끝까지 쓰는 200장이다
data = load_data()

print("1) load_data() 가 돌려준 묶음 (SemiData)")
total = len(data.x_train) + len(data.x_val) + len(data.x_unlabeled)
rows = [
    ("x_train / y_train", data.x_train, data.y_train, "라벨이 있는 학습 데이터"),
    ("x_val / y_val", data.x_val, data.y_val, "검증 데이터 (라벨 있음)"),
    ("x_unlabeled / y_unlabeled_true", data.x_unlabeled, data.y_unlabeled_true, "라벨이 없다고 가정"),
    ("x_test / y_test", data.x_test, data.y_test, "평가 데이터"),
]
for name, x, y, note in rows:
    print(f"   {name:<31} {tuple(x.shape)!s:<20} {tuple(y.shape)!s:<9} ← {note}")
print(f"   학습 + 검증 + 라벨 없음 = {total:,}장 (MNIST 학습 데이터 전체)")
print()

print(f"2) 클래스별 장수 (학습은 {TRAIN_PER_CLASS}장씩, 검증은 {VAL_PER_CLASS}장씩)")
print(f"   학습      : {torch.bincount(data.y_train).tolist()}")
print(f"   검증      : {torch.bincount(data.y_val).tolist()}")
print(f"   라벨 없음 : {torch.bincount(data.y_unlabeled_true).tolist()}  ← 남은 것이라 고르지 않다")
print()

print("3) 학습에 쓸 수 있는 정답은 얼마나 되나")
n_train, n_unlabeled = len(data.x_train), len(data.x_unlabeled)
print(f"   정답이 있는 학습 이미지 {n_train:,}장 : 정답이 없는 이미지 {n_unlabeled:,}장 = 1 : {n_unlabeled // n_train}")
print(f"   학습용 60,000장 가운데 {n_train / total * 100:.2f}%만 정답을 안다")
print()

print("4) 이미지와 라벨의 자료형")
print(f"   x_train {data.x_train.dtype}, 값 범위 {data.x_train.min().item():.1f}~{data.x_train.max().item():.1f}")
print(f"   y_train {data.y_train.dtype}, 앞 12개 {data.y_train[:12].tolist()}  ← 클래스 순서대로 뽑혀서 0이 먼저 나온다")
print()

print("5) 라벨이 있는 학습 데이터 200장 전부 (한 줄이 한 클래스)")
fig, axes = plt.subplots(10, 20, figsize=(8, 4.2))
for cls in range(10):
    imgs = data.x_train[data.y_train == cls]
    for j in range(20):
        axes[cls, j].imshow(imgs[j, 0], cmap="gray")
        axes[cls, j].axis("off")
fig.suptitle("All labeled training images: 20 per class x 10 classes = 200", fontsize=10)
fig.subplots_adjust(wspace=0.05, hspace=0.05, top=0.92)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "labeled_200.png", dpi=100)
print("[[image:labeled_200]]")

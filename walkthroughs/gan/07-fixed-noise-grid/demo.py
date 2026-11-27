import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from gan import (
    BATCH_SIZE,
    Discriminator,
    Generator,
    generate_grid,
    make_loader,
    sample_noise,
    to_grid,
    train_one_epoch,
)
from torch import nn
from torch.utils.data import DataLoader, Subset

from ptintro import set_seed

set_seed(2)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_IMAGES, N_EPOCHS = 6000, 16
dataset = Subset(make_loader().dataset, range(N_IMAGES))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
generator = Generator().to(device)
discriminator = Discriminator().to(device)
g_optim = torch.optim.Adam(generator.parameters(), lr=2e-4)
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
criterion = nn.BCEWithLogitsLoss()

print("1) to_grid: 이미지 배치 → 그림 한 장")
real = torch.stack([dataset[i][0] for i in range(16)])
grid = to_grid(real)
pixels = np.asarray(grid)
print(f"   입력 텐서 : {tuple(real.shape)}, 값 범위 {real.min():+.0f} ~ {real.max():+.0f}")
print(
    f"   결과      : {type(grid).__name__} 이미지, 크기 {grid.size} (가로, 세로), 모드 {grid.mode}"
)
print("               가로 = 8칸 × (28 + 테두리 2) + 2 = 242,  세로 = 2줄 × 30 + 2 = 62")
print(f"   픽셀 값   : {pixels.min()} ~ {pixels.max()}  ← -1은 0(검정), +1은 255(흰색)로 옮겨졌다")
print()

print("2) generate_grid: 잡음 → 그림 한 장")
shown = (0, 2, 4, 8, 16)  # 그림으로 남길 에폭
fixed_noise = sample_noise(16, device)  # 학습 내내 이 잡음 16개를 그대로 쓴다
other_noise = {epoch: sample_noise(16, device) for epoch in shown}  # 비교용: 에폭마다 다른 잡음
frames = {0: generate_grid(generator, fixed_noise)}
others = {0: generate_grid(generator, other_noise[0])}
print(
    f"   결과 크기 {frames[0].size}, 부른 뒤 generator.training = {generator.training}  ← eval()로 바꿔 놓는다"
)
with torch.inference_mode():
    out = generator(fixed_noise)
print(
    f"   inference_mode 안에서 만든 텐서의 requires_grad = {out.requires_grad}  ← 계산 그래프를 만들지 않는다"
)
print()

print(
    f"3) 학습하면서 에폭마다 찍기 (앞의 {N_IMAGES:,}장, {N_EPOCHS}에폭 = {len(loader) * N_EPOCHS}번 갱신으로 줄였다)"
)
for epoch in range(1, N_EPOCHS + 1):
    g_loss, d_loss = train_one_epoch(
        generator, discriminator, g_optim, d_optim, criterion, loader, device
    )
    if epoch in shown:
        frames[epoch] = generate_grid(generator, fixed_noise)
        others[epoch] = generate_grid(generator, other_noise[epoch])
        print(
            f"   {epoch:2d}에폭 뒤: 생성자 손실 {g_loss:.3f}, 판별자 손실 {d_loss:.3f}, 격자 2장 저장"
        )
print()

print("   왼쪽: 매번 같은 잡음(fixed_noise)    오른쪽: 에폭마다 다른 잡음")
fig, axes = plt.subplots(len(shown), 2, figsize=(8, 5.6))
for row, epoch in enumerate(shown):
    for col, grid in enumerate((frames[epoch], others[epoch])):
        axes[row, col].imshow(grid)
        axes[row, col].axis("off")
    axes[row, 0].set_title(f"epoch {epoch}  (same noise)", fontsize=9, loc="left")
    axes[row, 1].set_title(f"epoch {epoch}  (different noise each time)", fontsize=9, loc="left")
fig.tight_layout()
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "progress.png", dpi=100, bbox_inches="tight")
print("[[image:progress]]")
print("   → 왼쪽은 같은 자리의 그림이 에폭마다 어떻게 변하는지 따라갈 수 있다")
print("   → 오른쪽은 잡음이 매번 달라서, 그림이 바뀐 이유가 학습인지 잡음인지 구분할 수 없다")

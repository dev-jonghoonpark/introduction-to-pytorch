import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from gan import BATCH_SIZE, Discriminator, Generator, make_loader, sample_noise, train_one_epoch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.utils import make_grid

from ptintro import set_seed

set_seed(42)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_IMAGES, N_EPOCHS = 6000, 16
print(
    f"※ CPU에서 1분 안에 끝내려고 FashionMNIST 60,000장 가운데 앞의 {N_IMAGES:,}장만, {N_EPOCHS}에폭만 돈다"
)
dataset = Subset(make_loader().dataset, range(N_IMAGES))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
print(
    f"   배치 {len(loader)}개 × {N_EPOCHS}에폭 = 판별자와 생성자를 각각 {len(loader) * N_EPOCHS:,}번 갱신"
)
print()

generator = Generator().to(device)
discriminator = Discriminator().to(device)
g_optim = torch.optim.Adam(generator.parameters(), lr=2e-4)
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
criterion = nn.BCEWithLogitsLoss()

noise = sample_noise(32, device)  # 학습 전후에 같은 잡음으로 그림을 만들어 비교한다
check_real = torch.stack([dataset[i][0] for i in range(500)])  # 확률을 재는 데 쓸 진짜 500장
check_noise = sample_noise(500, device)


@torch.no_grad()
def images(noise):
    return make_grid(generator(noise), nrow=8, normalize=True, value_range=(-1, 1))


@torch.no_grad()
def probabilities():
    """판별자가 진짜 500장 / 가짜 500장에 준 '진짜일 확률'의 평균 (Dropout을 끄고 잰다)"""
    discriminator.eval()
    p_real = discriminator(check_real).sigmoid().mean().item()
    p_fake = discriminator(generator(check_noise)).sigmoid().mean().item()
    return p_real, p_fake


before = images(noise)

print("1) 한 에폭씩 돌리며 두 손실과 판별자의 판단을 본다")
print("   에폭   생성자 손실   판별자 손실   진짜에 준 확률   가짜에 준 확률")
p_real, p_fake = probabilities()
print(f"     {0:2d}        -             -            {p_real:.3f}           {p_fake:.3f}")
start = time.time()
for epoch in range(1, N_EPOCHS + 1):
    g_loss, d_loss = train_one_epoch(
        generator, discriminator, g_optim, d_optim, criterion, loader, device
    )
    if epoch <= 3 or epoch % 2 == 0:
        p_real, p_fake = probabilities()
        print(
            f"     {epoch:2d}      {g_loss:6.3f}        {d_loss:6.3f}          {p_real:.3f}           {p_fake:.3f}"
        )
elapsed = time.time() - start
print(
    "   → 두 손실 모두 0으로 내려가지 않고 오르내린다. 한쪽이 나아지면 다른 쪽 손실이 오르기 때문이다"
)
print()

print("2) 같은 잡음 32개로 만든 그림: 학습 전(왼쪽)과 학습 후(오른쪽)")
after = images(noise)
fig, axes = plt.subplots(1, 2, figsize=(8, 2.4))
for ax, grid, title in zip(axes, (before, after), ("before training", f"after {N_EPOCHS} epochs")):
    ax.imshow(grid.permute(1, 2, 0))
    ax.set_title(title, fontsize=10)
    ax.axis("off")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "before_after.png", dpi=100, bbox_inches="tight")
print("[[image:before_after]]")
print(f"   → {len(loader) * N_EPOCHS:,}번 갱신으로는 옷의 윤곽이 잡히기 시작하는 정도다")
print("     (완성본은 60,000장으로 30에폭, 즉 18,000번 갱신한다)")

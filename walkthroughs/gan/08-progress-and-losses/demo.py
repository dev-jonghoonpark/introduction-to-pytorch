import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from gan import (
    BATCH_SIZE,
    Discriminator,
    Generator,
    generate_grid,
    make_loader,
    plot_losses,
    sample_noise,
    save_progress,
    train_one_epoch,
)
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset

from ptintro import OUTPUT_DIR, set_seed

set_seed(42)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_IMAGES, N_EPOCHS = 6000, 16
print(f"※ 앞의 {N_IMAGES:,}장, {N_EPOCHS}에폭으로 줄여서 돈다 (완성본은 60,000장, 30에폭)")
print()
dataset = Subset(make_loader().dataset, range(N_IMAGES))
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
generator = Generator().to(device)
discriminator = Discriminator().to(device)
g_optim = torch.optim.Adam(generator.parameters(), lr=2e-4)
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
criterion = nn.BCEWithLogitsLoss()

print("1) 에폭마다 손실 두 개와 격자 한 장을 모은다")
fixed_noise = sample_noise(64, device)
frames, g_losses, d_losses = [], [], []
print("   에폭   생성자 손실   판별자 손실")
for epoch in range(1, N_EPOCHS + 1):
    g_loss, d_loss = train_one_epoch(
        generator, discriminator, g_optim, d_optim, criterion, loader, device
    )
    g_losses.append(g_loss)
    d_losses.append(d_loss)
    frames.append(generate_grid(generator, fixed_noise))
    print(f"     {epoch:2d}      {g_loss:6.3f}        {d_loss:6.3f}")
print(
    f"   모은 것: 격자 {len(frames)}장, 생성자 손실 {len(g_losses)}개, 판별자 손실 {len(d_losses)}개"
)
print()

print("2) save_progress(frames): 격자들을 GIF 한 파일로")
save_progress(frames)
gif = Image.open(OUTPUT_DIR / "ch08" / "05_gan_progress.gif")
print(
    f"   GIF를 다시 열어 보면: {gif.n_frames}프레임, 크기 {gif.size}, 프레임당 {gif.info['duration']}ms"
)
print()

print("3) plot_losses(g_losses, d_losses): 손실 곡선")
plot_losses(g_losses, d_losses)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_DIR / "ch08" / "05_gan_loss.png", image_dir / "loss.png")
print("[[image:loss]]")
print()

print("4) 손실과 그림을 나란히 놓고 보기")
best_g = min(range(N_EPOCHS), key=lambda i: g_losses[i]) + 1
best_d = min(range(N_EPOCHS), key=lambda i: d_losses[i]) + 1
print(f"   생성자 손실이 가장 낮은 에폭: {best_g:2d}에폭 ({g_losses[best_g - 1]:.3f})")
print(f"   판별자 손실이 가장 낮은 에폭: {best_d:2d}에폭 ({d_losses[best_d - 1]:.3f})")
shown = sorted({1, 4, 8, 12, N_EPOCHS, best_g, best_d})[:6]
fig, axes = plt.subplots(2, 3, figsize=(8, 5.8))
for ax in axes.flat:
    ax.axis("off")
for ax, epoch in zip(axes.flat, shown):
    ax.imshow(frames[epoch - 1])
    ax.set_title(
        f"epoch {epoch}:  G {g_losses[epoch - 1]:.2f} / D {d_losses[epoch - 1]:.2f}", fontsize=9
    )
fig.tight_layout()
fig.savefig(image_dir / "frames.png", dpi=100, bbox_inches="tight")
print("[[image:frames]]")
print(
    f"   → 생성자 손실이 가장 낮은 {best_g}에폭의 그림은 잡음이다. 판별자가 아직 서툴러서 속이기 쉬웠을 뿐이다"
)
print(
    f"   → 판별자 손실이 가장 낮은 {best_d}에폭은 64장이 거의 같은 그림이다. 생성자가 한 가지 그림만 내고 있다"
)
print(
    f"   → 마지막 {N_EPOCHS}에폭은 생성자 손실이 {best_g}에폭보다 높지만 그림은 가장 옷에 가깝고 종류도 여러 가지다"
)

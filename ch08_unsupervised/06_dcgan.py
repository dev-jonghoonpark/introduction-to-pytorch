"""8.4.2 DCGAN

Vanilla GAN의 완전 연결층을 합성곱 층으로 바꾼 GAN이다.
생성자는 전치 합성곱으로 노이즈를 28x28 이미지로 키우고, 판별자는 합성곱으로 이미지를 줄여 판별한다.
학습 루프는 05_gan.py와 같고 모델 구조와 옵티마이저 설정만 다르다.

교재의 구조(배치 정규화 없음, 판별자 드롭아웃 0.5, 301 에폭)는 학습이 매우 느려서
20 에폭을 돌려도 회색 화면에서 벗어나지 못했다. 여기서는 DCGAN 논문의 권장 설정을 따라
배치 정규화를 넣고 Adam의 beta1을 0.5로 낮췄다. 채널 수도 줄여 CPU에서 돌릴 수 있게 했다.

실행: uv run python ch08_unsupervised/06_dcgan.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.transforms.v2.functional import to_pil_image
from torchvision.utils import make_grid

from ptintro import DATA_DIR, MODEL_DIR, epochs, get_device, output_dir, save_fig, set_seed, subset

set_seed(42)
device = get_device()
print(f"사용 장치: {device}")

LATENT_SIZE = 128  # 생성자에 넣는 노이즈 벡터의 차원

# %%
# 데이터: 생성자의 Tanh 출력 범위와 맞추려고 픽셀 값을 -1~1로 정규화한다
transform = v2.Compose(
    [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5], [0.5])]
)
trainset = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
trainloader = DataLoader(subset(trainset, 500), batch_size=100, shuffle=True)


# %%
class Generator(nn.Module):
    """노이즈 벡터 → (1, 28, 28) 이미지. 전치 합성곱으로 1x1에서 28x28까지 키운다."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Unflatten(1, (LATENT_SIZE, 1, 1)),  # (배치, 128) → (배치, 128, 1, 1)
            nn.ConvTranspose2d(LATENT_SIZE, 128, 7, 1, bias=False),  # 1 → 7
            nn.BatchNorm2d(128),  # 층마다 값의 크기를 맞춰 학습 초반에 기울기가 잘 흐르게 한다
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),  # 7 → 14
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),  # 14 → 28
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """이미지 → 진짜일 가능성을 나타내는 로짓 1개. 합성곱으로 28x28에서 1x1까지 줄인다."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),  # 28 → 14
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),  # 14 → 7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 7, bias=False),  # 7 → 1
            nn.Flatten(),  # (배치, 1, 1, 1) → (배치, 1)
        )

    def forward(self, x):
        return self.net(x)


generator = Generator().to(device)
discriminator = Discriminator().to(device)

with torch.inference_mode():
    z = torch.randn(2, LATENT_SIZE, device=device)
    print(f"생성자 출력: {tuple(generator(z).shape)}", end=" | ")
    print(f"판별자 출력: {tuple(discriminator(generator(z)).shape)}")

# beta1을 기본값 0.9에서 0.5로 낮춘다. 상대가 계속 바뀌는 GAN에서는 지난 기울기를 덜 믿는 편이 안정적이다
g_optim = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
# 판별자가 로짓을 내보내므로 Sigmoid가 포함된 손실 함수를 쓴다
criterion = nn.BCEWithLogitsLoss()


# %%
def to_grid(images: torch.Tensor):
    """-1~1 범위의 이미지 배치를 8x8 격자 PIL 이미지로 바꾼다."""
    return to_pil_image(make_grid(images.cpu(), nrow=8, normalize=True, value_range=(-1, 1)))


# 학습 과정을 비교할 수 있도록 고정해 둔 노이즈
fixed_noise = torch.randn(64, LATENT_SIZE, device=device)
frames, g_losses, d_losses = [], [], []

# 교재는 301 에폭. 배치 정규화를 넣은 이 구조는 5 에폭이면 옷 모양이 뚜렷하다
num_epochs = epochs(5, quick=2)
for epoch in range(1, num_epochs + 1):
    generator.train()
    discriminator.train()
    g_running, d_running = 0.0, 0.0

    for real, _ in trainloader:
        real = real.to(device)
        z = torch.randn(real.size(0), LATENT_SIZE, device=device)
        fake = generator(z)

        # 1) 판별자 갱신: 진짜는 1, 가짜는 0. detach()로 생성자 쪽 그래프를 끊는다
        pred_real = discriminator(real)
        pred_fake = discriminator(fake.detach())
        d_loss = criterion(pred_real, torch.ones_like(pred_real)) + criterion(
            pred_fake, torch.zeros_like(pred_fake)
        )
        d_optim.zero_grad()
        d_loss.backward()
        d_optim.step()

        # 2) 생성자 갱신: 판별자가 가짜를 진짜(1)라고 판단하도록. 여기서는 detach 하지 않는다
        pred_fake = discriminator(fake)
        g_loss = criterion(pred_fake, torch.ones_like(pred_fake))
        g_optim.zero_grad()
        g_loss.backward()
        g_optim.step()

        g_running += g_loss.item()
        d_running += d_loss.item()

    g_losses.append(g_running / len(trainloader))
    d_losses.append(d_running / len(trainloader))

    # 에폭마다 같은 노이즈로 이미지를 만들어 둔다
    generator.eval()
    with torch.inference_mode():
        frames.append(to_grid(generator(fixed_noise)))

    print(f"[{epoch:3d}/{num_epochs}] 생성자 손실 {g_losses[-1]:.3f} | ", end="")
    print(f"판별자 손실 {d_losses[-1]:.3f}", flush=True)

# %%
# 가중치 저장
MODEL_DIR.mkdir(parents=True, exist_ok=True)
torch.save(generator.state_dict(), MODEL_DIR / "fmnist_dcgan_generator.pth")
torch.save(discriminator.state_dict(), MODEL_DIR / "fmnist_dcgan_discriminator.pth")

# %%
# 결과 저장: 학습 과정 GIF(imageio 대신 PIL 사용), 마지막 에폭 격자, 손실 그래프
out = output_dir("ch08")
frames[0].save(out / "06_dcgan_progress.gif", save_all=True, append_images=frames[1:], duration=300)
frames[-1].save(out / "06_dcgan_last_epoch.png")
print(
    f"그림 저장: outputs/ch08/06_dcgan_progress.gif, 06_dcgan_last_epoch.png (프레임 {len(frames)}장)"
)

plt.figure(figsize=(8, 4))
plt.plot(range(1, num_epochs + 1), g_losses, label="Generator")
plt.plot(range(1, num_epochs + 1), d_losses, label="Discriminator")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
save_fig("ch08", "06_dcgan_loss")

# %%
# 저장한 생성자를 다시 불러와 새 노이즈로 이미지를 만들어 본다
loaded = Generator().to(device)
loaded.load_state_dict(
    torch.load(MODEL_DIR / "fmnist_dcgan_generator.pth", map_location=device, weights_only=True)
)
loaded.eval()
with torch.inference_mode():
    samples = loaded(torch.randn(64, LATENT_SIZE, device=device))

plt.figure(figsize=(6, 6))
plt.imshow(to_grid(samples))
plt.axis("off")
save_fig("ch08", "06_dcgan_samples")

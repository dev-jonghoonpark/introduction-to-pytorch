"""8.4.1 Vanilla GAN

완전 연결층으로 만든 생성자와 판별자를 FashionMNIST로 적대적으로 학습시킨다.
생성자는 노이즈로 가짜 이미지를 만들고, 판별자는 진짜와 가짜를 구분한다.
에폭마다 같은 노이즈로 만든 이미지 격자를 모아 GIF로 저장하고, 두 손실의 변화를 그린다.

실행: uv run python ch08_unsupervised/05_gan.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from torchvision.transforms.v2.functional import to_pil_image
from torchvision.utils import make_grid

from ptintro import (
    DATA_DIR,
    MODEL_DIR,
    epochs,
    get_device,
    output_dir,
    save_fig,
    set_seed,
    subset,
)

LATENT_SIZE = 128  # 생성자에 넣는 노이즈 벡터의 차원
BATCH_SIZE = 100
LEARNING_RATE = 2e-4
GENERATOR_PATH = MODEL_DIR / "fmnist_gan_generator.pth"
DISCRIMINATOR_PATH = MODEL_DIR / "fmnist_gan_discriminator.pth"


# %%
# 데이터
def make_loader() -> DataLoader:
    """FashionMNIST 학습용 DataLoader. 라벨은 쓰지 않는다."""
    # 생성자의 Tanh 출력 범위와 맞추려고 픽셀 값을 -1~1로 정규화한다
    transform = v2.Compose(
        [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5], [0.5])]
    )
    trainset = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
    return DataLoader(subset(trainset, 2000), batch_size=BATCH_SIZE, shuffle=True)


# %%
# 모델
class Generator(nn.Module):
    """노이즈 벡터 (배치, 128) → 이미지 (배치, 1, 28, 28)"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_SIZE, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 784),
            nn.Tanh(),  # 출력 범위 -1~1
            nn.Unflatten(1, (1, 28, 28)),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """이미지 (배치, 1, 28, 28) → 진짜일 가능성을 나타내는 로짓 (배치, 1)"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),  # Sigmoid는 손실 함수(BCEWithLogitsLoss)가 대신 처리한다
        )

    def forward(self, x):
        return self.net(x)


def sample_noise(n: int, device: torch.device) -> torch.Tensor:
    """표준 정규 분포에서 노이즈 벡터 n개를 뽑는다."""
    return torch.randn(n, LATENT_SIZE, device=device)


# %%
# 학습: 한 배치에서 판별자와 생성자를 한 번씩 번갈아 갱신한다
def discriminator_step(discriminator, d_optim, criterion, real, fake) -> float:
    """판별자 갱신. 진짜는 1, 가짜는 0으로 맞히도록 학습한다."""
    pred_real = discriminator(real)
    # fake.detach()로 그래프를 끊어 판별자 손실이 생성자까지 역전파되지 않게 한다
    pred_fake = discriminator(fake.detach())
    loss_real = criterion(pred_real, torch.ones_like(pred_real))
    loss_fake = criterion(pred_fake, torch.zeros_like(pred_fake))
    loss = loss_real + loss_fake

    d_optim.zero_grad()
    loss.backward()
    d_optim.step()
    return loss.item()


def generator_step(discriminator, g_optim, criterion, fake) -> float:
    """생성자 갱신. 판별자가 가짜를 진짜(1)라고 판단하도록 학습한다."""
    # 이번에는 detach 하지 않아야 기울기가 판별자를 거쳐 생성자까지 전달된다
    pred_fake = discriminator(fake)
    loss = criterion(pred_fake, torch.ones_like(pred_fake))

    g_optim.zero_grad()
    loss.backward()
    # 생성자 가중치만 바뀐다(판별자에 쌓인 기울기는 다음 판별자 갱신의 zero_grad에서 지워진다)
    g_optim.step()
    return loss.item()


def train_one_epoch(generator, discriminator, g_optim, d_optim, criterion, loader, device):
    """한 에폭을 돌고 (생성자 평균 손실, 판별자 평균 손실)을 돌려준다."""
    generator.train()
    discriminator.train()
    g_running, d_running = 0.0, 0.0
    for real, _ in loader:
        real = real.to(device)
        fake = generator(sample_noise(real.size(0), device))
        # 순서: 판별자를 먼저 갱신하고, 갱신된 판별자로 생성자를 갱신한다
        d_running += discriminator_step(discriminator, d_optim, criterion, real, fake)
        g_running += generator_step(discriminator, g_optim, criterion, fake)
    return g_running / len(loader), d_running / len(loader)


# %%
# 결과 확인
def to_grid(images: torch.Tensor) -> Image.Image:
    """-1~1 범위의 이미지 배치를 8열 격자 PIL 이미지로 바꾼다."""
    return to_pil_image(make_grid(images.cpu(), nrow=8, normalize=True, value_range=(-1, 1)))


@torch.inference_mode()
def generate_grid(generator, noise: torch.Tensor) -> Image.Image:
    """노이즈로 이미지를 만들어 격자 한 장으로 돌려준다."""
    generator.eval()
    return to_grid(generator(noise))


def save_progress(frames: list[Image.Image]) -> None:
    """에폭별 격자를 GIF(imageio 대신 PIL 사용)와 마지막 에폭 PNG로 저장한다."""
    out = output_dir("ch08")
    gif_path = out / "05_gan_progress.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=300)
    frames[-1].save(out / "05_gan_last_epoch.png")
    print(f"그림 저장: outputs/ch08/{gif_path.name}, 05_gan_last_epoch.png ({len(frames)}프레임)")


def plot_losses(g_losses: list[float], d_losses: list[float]) -> None:
    """에폭별 생성자/판별자 손실 그래프를 저장한다."""
    xs = range(1, len(g_losses) + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(xs, g_losses, label="Generator")
    plt.plot(xs, d_losses, label="Discriminator")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    save_fig("ch08", "05_gan_loss")


# %%
# 가중치 저장과 불러오기
def save_models(generator, discriminator) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), GENERATOR_PATH)
    torch.save(discriminator.state_dict(), DISCRIMINATOR_PATH)


def load_generator(device: torch.device) -> Generator:
    """저장해 둔 가중치로 생성자를 만든다."""
    generator = Generator().to(device)
    state = torch.load(GENERATOR_PATH, map_location=device, weights_only=True)
    generator.load_state_dict(state)
    return generator


# %%
def main():
    set_seed(42)
    device = get_device()
    print(f"사용 장치: {device}")

    loader = make_loader()
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    g_optim = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE)
    d_optim = torch.optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)
    # Sigmoid + BCELoss를 한 번에 계산해 수치적으로 더 안정적이다
    criterion = nn.BCEWithLogitsLoss()

    # 학습 과정을 비교할 수 있도록 고정해 둔 노이즈
    fixed_noise = sample_noise(64, device)
    frames, g_losses, d_losses = [], [], []

    # 교재는 151 에폭. 여기서는 시간을 줄이려고 30 에폭만 돈다
    num_epochs = epochs(30, quick=2)
    for epoch in range(1, num_epochs + 1):
        g_loss, d_loss = train_one_epoch(
            generator, discriminator, g_optim, d_optim, criterion, loader, device
        )
        g_losses.append(g_loss)
        d_losses.append(d_loss)
        frames.append(generate_grid(generator, fixed_noise))
        if epoch == 1 or epoch % 5 == 0 or epoch == num_epochs:
            print(f"[{epoch:3d}/{num_epochs}] 생성자 손실 {g_loss:.3f} | 판별자 손실 {d_loss:.3f}")

    save_models(generator, discriminator)
    save_progress(frames)
    plot_losses(g_losses, d_losses)

    # 저장한 생성자를 다시 불러와 새 노이즈로 이미지를 만들어 본다
    samples = generate_grid(load_generator(device), sample_noise(64, device))
    plt.figure(figsize=(6, 6))
    plt.imshow(samples)
    plt.axis("off")
    save_fig("ch08", "05_gan_samples")


if __name__ == "__main__":
    main()

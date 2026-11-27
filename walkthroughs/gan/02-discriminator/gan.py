"""8.4.1 Vanilla GAN

완전 연결층으로 만든 생성자와 판별자를 FashionMNIST로 적대적으로 학습시킨다.
생성자는 노이즈로 가짜 이미지를 만들고, 판별자는 진짜와 가짜를 구분한다.
에폭마다 같은 노이즈로 만든 이미지 격자를 모아 GIF로 저장하고, 두 손실의 변화를 그린다.

실행: uv run python ch08_unsupervised/05_gan.py
"""

# %%
import torch
from torch import nn

LATENT_SIZE = 128  # 생성자에 넣는 노이즈 벡터의 차원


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

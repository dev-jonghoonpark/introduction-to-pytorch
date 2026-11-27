"""8.3.3 합성곱 오토인코더

인코더는 합성곱(Conv2d)으로 이미지를 줄여 10차원 잠재 변수를 만들고,
디코더는 전치 합성곱(ConvTranspose2d)으로 다시 28x28 이미지로 키운다.
이미지의 공간 구조를 살리므로 완전 연결 오토인코더보다 복원이 선명하다.

실행: uv run python ch08_unsupervised/04_conv_autoencoder.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import DATA_DIR, epochs, get_device, save_fig, set_seed, subset

set_seed(42)
device = get_device()
print(f"사용 장치: {device}")

# %%
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
trainset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
trainloader = DataLoader(subset(trainset, 2000), batch_size=50, shuffle=True)
testloader = DataLoader(testset, batch_size=50, shuffle=False)


# %%
class Autoencoder(nn.Module):
    def __init__(self, k: int = 16, latent_size: int = 10):
        super().__init__()
        # 인코더: (1, 28, 28) → (k, 13, 13) → (2k, 6, 6) → (4k, 4, 4) → 10
        self.encoder = nn.Sequential(
            nn.Conv2d(1, k, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(k, 2 * k, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(2 * k, 4 * k, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),  # 4차원 특징 맵 → 2차원 (배치, 4k*4*4)
            nn.Linear(4 * k * 4 * 4, latent_size),
            nn.ReLU(),
        )
        # 디코더: 인코더의 역순. 전치 합성곱은 특징 맵의 크기를 키운다
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, 4 * k * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (4 * k, 4, 4)),  # 2차원 → 4차원 (배치, 4k, 4, 4)
            nn.ConvTranspose2d(4 * k, 2 * k, 3, stride=1),  # 4 → 6
            nn.ReLU(),
            nn.ConvTranspose2d(2 * k, k, 3, stride=2),  # 6 → 13
            nn.ReLU(),
            # output_padding=1: stride 2에서 생기는 크기 모호성을 풀어 13 → 28로 맞춘다
            nn.ConvTranspose2d(k, 1, 3, stride=2, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 층마다 크기가 어떻게 바뀌는지 확인
with torch.inference_mode():
    dummy = torch.zeros(1, 1, 28, 28, device=device)
    latent = model.encoder(dummy)
    print(f"입력 {tuple(dummy.shape)} → 잠재 변수 {tuple(latent.shape)}", end=" ")
    print(f"→ 출력 {tuple(model.decoder(latent).shape)}")

# %%
# 학습 (교재는 51 에폭. 여기서는 시간을 줄이려고 10 에폭만 돈다)
num_epochs = epochs(10, quick=2)
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss = 0.0
    for inputs, _ in trainloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"[{epoch:2d}/{num_epochs}] 학습 손실: {running_loss / len(trainloader):.4f}")

# %%
# 평가: 테스트 이미지의 복원 오차와 복원 결과
model.eval()
test_loss = 0.0
with torch.inference_mode():
    for inputs, _ in testloader:
        inputs = inputs.to(device)
        test_loss += criterion(model(inputs), inputs).item()
    samples = next(iter(testloader))[0][:10].to(device)
    recon = model(samples)
print(f"테스트 복원 손실(MSE): {test_loss / len(testloader):.4f}")

fig, axes = plt.subplots(2, 10, figsize=(10, 2.3))
for i in range(10):
    axes[0, i].imshow(samples[i, 0].cpu().numpy(), cmap="gray")
    axes[1, i].imshow(recon[i, 0].cpu().numpy(), cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].axis("off")
fig.suptitle("top: input / bottom: reconstruction")
save_fig("ch08", "04_conv_autoencoder")

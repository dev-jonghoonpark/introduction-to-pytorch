"""8.3.1 스택 오토인코더

완전 연결층을 쌓은 인코더로 MNIST 이미지(784차원)를 10차원 잠재 변수로 압축하고,
디코더로 다시 784차원 이미지를 복원한다. 정답 라벨 없이 "입력 = 목표"로 학습한다.

실행: uv run python ch08_unsupervised/02_stacked_autoencoder.py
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
# 데이터: 라벨은 쓰지 않고 이미지(0~1 범위)만 사용한다
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
trainset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
trainloader = DataLoader(subset(trainset, 2000), batch_size=50, shuffle=True)
testloader = DataLoader(testset, batch_size=50, shuffle=False)


# %%
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 인코더: 784 → 128 → 32 → 10 으로 점점 압축
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
            nn.ReLU(),
        )
        # 디코더: 인코더를 뒤집은 구조로 10 → 784 복원
        self.decoder = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Unflatten(1, (1, 28, 28)),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# %%
# 학습: 출력 이미지가 입력 이미지와 같아지도록 MSE를 줄인다
# (교재는 51 에폭. 여기서는 시간을 줄이려고 15 에폭만 돈다)
num_epochs = epochs(15, quick=2)
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss = 0.0
    for inputs, _ in trainloader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, inputs)  # 라벨 대신 입력 이미지가 목표

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"[{epoch:2d}/{num_epochs}] 학습 손실: {running_loss / len(trainloader):.4f}")

# %%
# 평가: 학습에 쓰지 않은 테스트 이미지의 복원 오차와 복원 결과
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
    axes[1, i].imshow(recon[i, 0].cpu().clamp(0, 1).numpy(), cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].axis("off")
fig.suptitle("top: input / bottom: reconstruction")
save_fig("ch08", "02_stacked_autoencoder")

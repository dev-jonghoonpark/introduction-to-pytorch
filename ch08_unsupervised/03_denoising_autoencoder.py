"""8.3.2 디노이징 오토인코더

입력 이미지에 가우시안 노이즈를 섞어 넣고, 출력은 노이즈가 없는 원본과 같아지도록 학습한다.
모델이 입력을 그대로 베끼지 못하므로 데이터의 본질적인 특징을 잡아내게 된다.

실행: uv run python ch08_unsupervised/03_denoising_autoencoder.py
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

NOISE_STD = 0.5  # 입력에 더할 가우시안 노이즈의 표준편차

# %%
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
trainset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
testset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
trainloader = DataLoader(subset(trainset, 2000), batch_size=50, shuffle=True)
testloader = DataLoader(testset, batch_size=50, shuffle=False)


# %%
def add_noise(x: torch.Tensor) -> torch.Tensor:
    """평균 0, 표준편차 NOISE_STD인 가우시안 노이즈를 더한다."""
    return x + NOISE_STD * torch.randn_like(x)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Sigmoid(),  # 픽셀 값 범위(0~1)에 맞춘다
            nn.Unflatten(1, (1, 28, 28)),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# %%
# 학습: 입력은 노이즈가 섞인 이미지, 목표는 깨끗한 원본
# (교재는 51 에폭. 여기서는 시간을 줄이려고 15 에폭만 돈다)
num_epochs = epochs(15, quick=2)
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss = 0.0
    for inputs, _ in trainloader:
        inputs = inputs.to(device)
        outputs = model(add_noise(inputs))
        loss = criterion(outputs, inputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"[{epoch:2d}/{num_epochs}] 학습 손실: {running_loss / len(trainloader):.4f}")

# %%
# 평가: 테스트 이미지에 노이즈를 넣고 얼마나 원본에 가깝게 되돌리는지 본다
model.eval()
test_loss = 0.0
with torch.inference_mode():
    for inputs, _ in testloader:
        inputs = inputs.to(device)
        test_loss += criterion(model(add_noise(inputs)), inputs).item()
    samples = next(iter(testloader))[0][:10].to(device)
    noisy = add_noise(samples)
    recon = model(noisy)
print(f"테스트 복원 손실(MSE): {test_loss / len(testloader):.4f}")

rows = [("input", samples), ("noisy", noisy), ("denoised", recon)]
fig, axes = plt.subplots(3, 10, figsize=(10, 3.4))
for r, (_, images) in enumerate(rows):
    for i in range(10):
        axes[r, i].imshow(images[i, 0].cpu().clamp(0, 1).numpy(), cmap="gray")
        axes[r, i].axis("off")
fig.suptitle(" / ".join(name for name, _ in rows) + " (top to bottom)")
save_fig("ch08", "03_denoising_autoencoder")

"""8.6 깊은 K-평균 알고리즘 (Deep K-Means)

합성곱 오토인코더와 K-평균을 한꺼번에 학습한다. 인코더가 만든 잠재 변수가
"이미지를 복원할 수 있으면서(복원 손실) 군집 중심 근처에 모이도록(군집 손실)" 만든다.
라벨 없이 학습한 뒤, 군집 번호와 실제 숫자를 헝가리안 알고리즘으로 짝지어 군집 정확도를 잰다.

실행: uv run python ch08_unsupervised/08_deep_kmeans.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.manifold import TSNE
from torch import nn
from torchvision import datasets

from ptintro import DATA_DIR, MODEL_DIR, QUICK, epochs, get_device, save_fig, set_seed

BATCH_SIZE = 128
NUM_CLUSTERS = 10
LATENT_SIZE = 10
LAMBDA = 1e-3  # 군집 손실 가중치(alpha)의 최댓값
CKPT_PATH = MODEL_DIR / "deep_kmeans.pth"


# %%
# 데이터
def to_tensor_images(images: torch.Tensor) -> torch.Tensor:
    """MNIST 원본 (N, 28, 28) uint8 → (N, 1, 28, 28) float, 0~1 범위"""
    return images.unsqueeze(1).float() / 255


def load_data(device: torch.device):
    """(학습 이미지, 테스트 이미지, 테스트 라벨)을 돌려준다.

    에폭을 여러 번 돌아야 하므로 MNIST 전체를 텐서 하나로 만들어 장치에 올려 둔다.
    DataLoader로 매번 한 장씩 변환하는 것보다 훨씬 빠르다. 라벨은 평가할 때만 쓴다.
    """
    trainset = datasets.MNIST(DATA_DIR, train=True, download=True)
    testset = datasets.MNIST(DATA_DIR, train=False, download=True)
    n_train, n_test = (2000, 1000) if QUICK else (len(trainset), len(testset))
    train_x = to_tensor_images(trainset.data[:n_train]).to(device)
    test_x = to_tensor_images(testset.data[:n_test]).to(device)
    test_y = testset.targets[:n_test].numpy()
    return train_x, test_x, test_y


# %%
# 모델
class Encoder(nn.Module):
    """이미지 (배치, 1, 28, 28) → 잠재 변수 (배치, latent_size)"""

    def __init__(self, latent_size: int, k: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, k, 3, stride=2),  # 28 → 13
            nn.ReLU(),
            nn.Conv2d(k, 2 * k, 3, stride=2),  # 13 → 6
            nn.ReLU(),
            nn.Conv2d(2 * k, 4 * k, 3, stride=1),  # 6 → 4
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * k * 4 * 4, latent_size),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """잠재 변수 (배치, latent_size) → 이미지 (배치, 1, 28, 28)"""

    def __init__(self, latent_size: int, k: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_size, 4 * k * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (4 * k, 4, 4)),
            nn.ConvTranspose2d(4 * k, 2 * k, 3, stride=1),  # 4 → 6
            nn.ReLU(),
            nn.ConvTranspose2d(2 * k, k, 3, stride=2),  # 6 → 13
            nn.ReLU(),
            nn.ConvTranspose2d(k, 1, 3, stride=2, output_padding=1),  # 13 → 28
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class KMeans(nn.Module):
    """군집 중심을 학습 가능한 파라미터로 둔 K-평균."""

    def __init__(self, num_clusters: int, latent_size: int):
        super().__init__()
        self.centroids = nn.Parameter(torch.rand(num_clusters, latent_size))

    def forward(self, z):
        """각 잠재 변수의 군집 번호 (배치,)와 그 군집의 중심 (배치, latent_size)을 돌려준다."""
        # 가장 가까운 중심을 고르는 일(argmin)은 미분할 수 없으므로 기울기 없이 계산한다
        with torch.no_grad():
            assign = torch.cdist(z, self.centroids).argmin(dim=1)
        return assign, self.centroids[assign]


# %%
# 학습
def cluster_weight(epoch: int, t1: int, t2: int) -> float:
    """에폭에 따른 군집 손실 가중치 alpha.

    처음(t1까지)에는 아주 작게 두어 오토인코더가 먼저 자리를 잡게 하고,
    t1~t2 구간에서 서서히 키운 뒤, t2부터는 LAMBDA로 고정한다.
    """
    if epoch <= t1:
        return LAMBDA / (t2 - t1)
    if epoch < t2:
        return LAMBDA * (epoch - t1) / (t2 - t1)
    return LAMBDA


def compute_loss(encoder, decoder, kmeans, inputs, alpha: float) -> torch.Tensor:
    """손실 = 복원 손실 + alpha * 군집 손실"""
    latent = encoder(inputs)
    outputs = decoder(latent)
    _, centroids = kmeans(latent)
    loss_rec = nn.functional.mse_loss(outputs, inputs)  # 입력을 얼마나 잘 복원하는가
    loss_clt = nn.functional.mse_loss(latent, centroids)  # 잠재 변수가 자기 군집 중심에 가까운가
    return loss_rec + alpha * loss_clt


def train_one_epoch(encoder, decoder, kmeans, optimizer, train_x, alpha: float) -> float:
    """한 에폭을 돌고 평균 손실을 돌려준다."""
    encoder.train()
    decoder.train()
    running_loss, n_batches = 0.0, 0
    # 매 에폭 순서를 섞어 미니배치로 나눈다
    for idx in torch.randperm(len(train_x), device=train_x.device).split(BATCH_SIZE):
        loss = compute_loss(encoder, decoder, kmeans, train_x[idx], alpha)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        n_batches += 1
    return running_loss / n_batches


# %%
# 평가
@torch.inference_mode()
def predict(encoder, kmeans, x: torch.Tensor):
    """(잠재 변수, 군집 번호)를 넘파이 배열로 돌려준다."""
    encoder.eval()
    latents, assigns = [], []
    for batch in x.split(1000):
        z = encoder(batch)
        assign, _ = kmeans(z)
        latents.append(z.cpu())
        assigns.append(assign.cpu())
    return torch.cat(latents).numpy(), torch.cat(assigns).numpy()


def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """군집 정확도. 군집 번호는 실제 라벨과 순서가 다르므로 가장 잘 맞는 짝을 찾아 계산한다."""
    d = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)  # w[i, j]: 군집 i에 속한 라벨 j의 개수
    np.add.at(w, (y_pred, y_true), 1)
    # 헝가리안 알고리즘: 맞는 개수의 합이 최대가 되도록 군집과 라벨을 일대일로 짝짓는다
    rows, cols = linear_sum_assignment(w, maximize=True)
    return float(w[rows, cols].sum() / y_pred.size)


# %%
# 가중치 저장과 불러오기
def save_checkpoint(encoder, decoder, kmeans) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "kmeans": kmeans.state_dict(),
    }
    torch.save(state, CKPT_PATH)


def load_checkpoint(encoder, decoder, kmeans, device: torch.device) -> None:
    state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    encoder.load_state_dict(state["encoder"])
    decoder.load_state_dict(state["decoder"])
    kmeans.load_state_dict(state["kmeans"])


# %%
# 그림
@torch.inference_mode()
def plot_reconstruction(encoder, decoder, samples: torch.Tensor) -> None:
    """원본(위)과 복원 이미지(아래)를 나란히 그린다."""
    encoder.eval()
    decoder.eval()
    recon = decoder(encoder(samples))
    n = len(samples)
    fig, axes = plt.subplots(2, n, figsize=(n, 2.3))
    for i in range(n):
        axes[0, i].imshow(samples[i, 0].cpu().numpy(), cmap="gray")
        axes[1, i].imshow(recon[i, 0].cpu().numpy(), cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("top: input / bottom: reconstruction")
    save_fig("ch08", "08_deep_kmeans_reconstruction")


def plot_tsne(latents: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """잠재 변수를 t-SNE(10.2절)로 2차원에 펼쳐, 실제 숫자(왼쪽)와 군집(오른쪽)으로 색칠한다."""
    embedded = TSNE(n_components=2, random_state=0).fit_transform(latents)
    _, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, colors, title in [(axes[0], y_true, "true digit"), (axes[1], y_pred, "cluster")]:
        for c in range(NUM_CLUSTERS):
            mask = colors == c
            ax.scatter(embedded[mask, 0], embedded[mask, 1], s=6, color=f"C{c}", label=str(c))
        ax.set_title(title)
        ax.legend(markerscale=3, fontsize=8)
    save_fig("ch08", "08_deep_kmeans_tsne")


# %%
def main():
    set_seed(42)
    device = get_device()
    print(f"사용 장치: {device}")

    train_x, test_x, test_y = load_data(device)
    print(f"학습 {tuple(train_x.shape)}, 테스트 {tuple(test_x.shape)}")

    encoder = Encoder(LATENT_SIZE).to(device)
    decoder = Decoder(LATENT_SIZE).to(device)
    kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE).to(device)
    # 세 모듈의 파라미터(군집 중심 포함)를 옵티마이저 하나로 함께 학습한다
    params = [*encoder.parameters(), *decoder.parameters(), *kmeans.parameters()]
    optimizer = torch.optim.Adam(params, lr=1e-3)

    # 교재는 300 에폭, T1=50, T2=200. 여기서는 같은 비율로 줄였다
    num_epochs = epochs(30, quick=3)
    t1, t2 = num_epochs // 6, num_epochs * 2 // 3
    eval_every = max(1, num_epochs // 10)
    best_loss = float("inf")

    for epoch in range(num_epochs):
        alpha = cluster_weight(epoch, t1, t2)
        avg_loss = train_one_epoch(encoder, decoder, kmeans, optimizer, train_x, alpha)

        if epoch % eval_every == 0 or epoch == num_epochs - 1:
            acc = cluster_acc(test_y, predict(encoder, kmeans, test_x)[1])
            print(
                f"[{epoch + 1:3d}/{num_epochs}] alpha {alpha:.2e} | 학습 손실 {avg_loss:.4f}",
                end="",
            )
            print(f" | 테스트 군집 정확도 {acc:.3f}")

        # 학습 손실이 가장 낮았던 시점의 가중치를 저장한다
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(encoder, decoder, kmeans)

    # 저장한 가중치를 불러와 최종 평가
    load_checkpoint(encoder, decoder, kmeans, device)
    latents, y_pred = predict(encoder, kmeans, test_x)
    print(f"최종 테스트 군집 정확도: {cluster_acc(test_y, y_pred):.3f}")

    plot_reconstruction(encoder, decoder, test_x[:10])
    # t-SNE는 오래 걸리므로 3,000개만 그린다
    n_plot = min(3000, len(latents))
    plot_tsne(latents[:n_plot], test_y[:n_plot], y_pred[:n_plot])


if __name__ == "__main__":
    main()

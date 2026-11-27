import numpy as np
import torch
from deep_kmeans import LATENT_SIZE, Decoder, Encoder, cluster_acc, load_data
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans as SklearnKMeans
from torch import nn

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
device = torch.device("cpu")
train_x, test_x, test_y = load_data(device)

# demo는 1분 안에 끝나야 하므로 학습 6,000장, 테스트 2,000장만 쓴다
N_TRAIN, N_TEST, EPOCHS = 6000, 2000, 10
train_x, test_x, test_y = train_x[:N_TRAIN], test_x[:N_TEST], test_y[:N_TEST]


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """cluster_acc 안에서 만드는 표와 같은 것. w[i, j] = 군집 i에 들어간 숫자 j의 개수"""
    d = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    return w


def print_table(w: np.ndarray, indent: str = "   ") -> None:
    print(f"{indent}숫자   |" + "".join(f"{j:>5}" for j in range(w.shape[1])))
    for i, row in enumerate(w):
        print(f"{indent}군집 {i} |" + "".join(f"{v:>5}" for v in row))


print("1) 손으로 만든 작은 예: 그림 9장, 숫자 3종류(0, 1, 2)")
y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
y_pred = np.array([2, 2, 2, 0, 0, 0, 1, 1, 0])
print(f"   실제 숫자 y_true : {y_true.tolist()}")
print(f"   군집 번호 y_pred : {y_pred.tolist()}")
print("   같은 숫자끼리 거의 완벽하게 묶였다. 그런데 번호를 그대로 비교하면")
print(
    f"   (y_true == y_pred).mean() = {(y_true == y_pred).mean():.3f}  ← 한 장도 안 맞은 것으로 나온다"
)
print()

print("2) 혼동 표: 행은 군집, 열은 실제 숫자")
w = confusion(y_true, y_pred)
print_table(w)
rows, cols = linear_sum_assignment(w, maximize=True)
print(
    "   헝가리안 알고리즘이 고른 짝: "
    + ", ".join(f"군집 {r} → 숫자 {c}" for r, c in zip(rows, cols))
)
print(
    f"   짝지은 칸의 합 {' + '.join(str(w[r, c]) for r, c in zip(rows, cols))} = {w[rows, cols].sum()}"
)
print(f"   cluster_acc = {w[rows, cols].sum()} / {y_pred.size} = {cluster_acc(y_true, y_pred):.3f}")
print()

print(
    f"3) 진짜 데이터: MNIST 테스트 {N_TEST:,}장의 픽셀 784개에 보통의 K-평균(scikit-learn)을 돌린다"
)
pixels = test_x.reshape(N_TEST, -1).numpy()
pred_pixel = SklearnKMeans(n_clusters=10, n_init=3, random_state=0).fit_predict(pixels)
w = confusion(test_y, pred_pixel)
print_table(w)
rows, cols = linear_sum_assignment(w, maximize=True)
print("   짝: " + ", ".join(f"{r}→{c}" for r, c in zip(rows, cols)) + "  (군집→숫자)")
print(f"   {(test_y == pred_pixel).mean():.3f}  ← 번호를 그대로 비교한 정확도")
print(f"   {cluster_acc(test_y, pred_pixel):.3f}  ← 짝을 맞춘 군집 정확도")
print()

print("4) 같은 K-평균을 오토인코더의 잠재 변수 10개에 돌리면")
print(f"   (3단계처럼 복원 손실만으로 학습. 학습 {N_TRAIN:,}장, {EPOCHS} 에폭, 시드 2)")
torch.manual_seed(2)
encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=1e-3)
for _ in range(EPOCHS):
    for idx in torch.randperm(N_TRAIN).split(128):
        x = train_x[idx]
        loss = nn.functional.mse_loss(decoder(encoder(x)), x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
with torch.no_grad():
    latents = encoder(test_x).numpy()
    rec = nn.functional.mse_loss(decoder(encoder(test_x)), test_x).item()
pred_latent = SklearnKMeans(n_clusters=10, n_init=3, random_state=0).fit_predict(latents)
print(f"   테스트 복원 손실 {rec:.4f},  잠재 변수 {latents.shape}")
print(f"   픽셀 공간 K-평균   (784차원) : 군집 정확도 {cluster_acc(test_y, pred_pixel):.3f}")
print(f"   잠재 공간 K-평균   ( 10차원) : 군집 정확도 {cluster_acc(test_y, pred_latent):.3f}")

import os
from pathlib import Path

import deep_kmeans
import matplotlib.pyplot as plt
import numpy as np
import torch
from deep_kmeans import (
    LATENT_SIZE,
    NUM_CLUSTERS,
    Decoder,
    Encoder,
    KMeans,
    cluster_acc,
    cluster_weight,
    load_data,
    plot_reconstruction,
    plot_tsne,
    predict,
    train_one_epoch,
)

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=80, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


# 그림 함수는 outputs/ch08/ 에 저장한다. demo에서는 저장 위치만 바꿔 끼운다
deep_kmeans.save_fig = save_fig_here

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
torch.manual_seed(42)
device = torch.device("cpu")
train_x, test_x, test_y = load_data(device)

# demo는 1분 안에 끝나야 하므로 학습 6,000장, 12 에폭만 돌고, 그림은 테스트 1,000장으로 그린다
N_TRAIN, N_TEST, EPOCHS = 6000, 1000, 12
train_x, test_x, test_y = train_x[:N_TRAIN], test_x[:N_TEST], test_y[:N_TEST]
t1, t2 = EPOCHS // 6, EPOCHS * 2 // 3

encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)
params = [*encoder.parameters(), *decoder.parameters(), *kmeans.parameters()]
optimizer = torch.optim.Adam(params, lr=1e-3)

print(f"1) 그릴 모델을 먼저 학습한다 (학습 {N_TRAIN:,}장, {EPOCHS} 에폭으로 줄여서 실행)")
for epoch in range(EPOCHS):
    alpha = cluster_weight(epoch, t1, t2)
    avg_loss = train_one_epoch(encoder, decoder, kmeans, optimizer, train_x, alpha)
latents, y_pred = predict(encoder, kmeans, test_x)
counts = np.bincount(y_pred, minlength=NUM_CLUSTERS)
print(f"   마지막 에폭 학습 손실 {avg_loss:.4f}")
print(
    f"   테스트 {N_TEST:,}장 군집 정확도 {cluster_acc(test_y, y_pred):.3f},  군집별 이미지 수 {counts.tolist()}"
)
print(
    "   → 전체 실행(60,000장, 30 에폭)에 한참 못 미치는 덜 익은 모델이다. 그림도 그 상태를 보여 준다"
)
print()

print("2) plot_reconstruction: 위는 입력, 아래는 복원")
plot_reconstruction(encoder, decoder, test_x[:10])
print()

print(
    f"3) plot_tsne: 잠재 변수 {latents.shape} 를 2차원으로 펼친다. 왼쪽은 실제 숫자, 오른쪽은 군집 번호로 색칠"
)
plot_tsne(latents, test_y, y_pred)
print(
    "   → 두 그림에서 점의 위치는 같고 색만 다르다. 왼쪽에서 같은 색끼리 뭉친 덩어리가 오른쪽에서도 한 색이면 그 숫자를 군집으로 잡아낸 것이다"
)
print("   → 색 번호는 맞지 않아도 된다. 군집 번호 3이 숫자 3이라는 보장이 없기 때문이다 (4단계)")

import numpy as np
import torch
from deep_kmeans import (
    BATCH_SIZE,
    LATENT_SIZE,
    NUM_CLUSTERS,
    Decoder,
    Encoder,
    KMeans,
    cluster_acc,
    load_data,
    predict,
    train_one_epoch,
)

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
torch.manual_seed(42)
device = torch.device("cpu")
train_x, test_x, test_y = load_data(device)

# demo는 1분 안에 끝나야 하므로 학습 6,000장, 테스트 2,000장, 12 에폭만 돈다
N_TRAIN, N_TEST, EPOCHS = 6000, 2000, 12
ALPHA = 1e-3  # 군집 손실의 비중. 이 단계에서는 고정해 둔다
train_x, test_x, test_y = train_x[:N_TRAIN], test_x[:N_TEST], test_y[:N_TEST]

encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)

print("1) 옵티마이저 하나에 세 모듈의 파라미터를 모두 넘긴다")
params = [*encoder.parameters(), *decoder.parameters(), *kmeans.parameters()]
optimizer = torch.optim.Adam(params, lr=1e-3)
for name, module in [("encoder", encoder), ("decoder", decoder), ("kmeans", kmeans)]:
    print(f"   {name:<8}{sum(p.numel() for p in module.parameters()):>7,}개")
print(f"   → 합계 {sum(p.numel() for p in params):,}개. 이 가운데 100개가 군집 중심이다")
steps = len(torch.randperm(N_TRAIN).split(BATCH_SIZE))
print(f"   한 에폭 = {N_TRAIN:,}장 / 배치 {BATCH_SIZE} = {steps} 스텝")
print()

print(
    f"2) train_one_epoch 을 {EPOCHS}번 부른다 (학습 {N_TRAIN:,}장, 테스트 {N_TEST:,}장으로 줄여서 실행. alpha={ALPHA} 고정)"
)
start = kmeans.centroids.detach().clone()
print("   (맨 오른쪽은 군집 0~9 에 들어간 테스트 이미지 수)")
_, y_pred = predict(encoder, kmeans, test_x)
counts = np.bincount(y_pred, minlength=NUM_CLUSTERS)
print(
    f"   에폭  0 | 학습 손실    -   | 군집 정확도 {cluster_acc(test_y, y_pred):.3f} | 쓰인 군집 {(counts > 0).sum():2d} | {counts.tolist()}"
)
for epoch in range(EPOCHS):
    avg_loss = train_one_epoch(encoder, decoder, kmeans, optimizer, train_x, ALPHA)
    _, y_pred = predict(encoder, kmeans, test_x)
    counts = np.bincount(y_pred, minlength=NUM_CLUSTERS)
    acc = cluster_acc(test_y, y_pred)
    print(
        f"   에폭 {epoch + 1:2d} | 학습 손실 {avg_loss:.4f} | 군집 정확도 {acc:.3f} | 쓰인 군집 {(counts > 0).sum():2d} | {counts.tolist()}"
    )
print()

print(f"3) {EPOCHS} 에폭({EPOCHS * steps} 스텝) 동안 중심이 움직인 거리")
moved = (kmeans.centroids.detach() - start).norm(dim=1)
print("   " + "  ".join(f"{k}:{d:.3f}" for k, d in enumerate(moved.tolist())))
print(
    f"   → 위 표에서 이미지를 거의 받지 못한 군집(0, 4, 7)의 중심은 거의 제자리다. 정확도 {acc:.3f} 은 아직 낮다. 중심이 제 군집을 찾아가기 시작한 단계다"
)

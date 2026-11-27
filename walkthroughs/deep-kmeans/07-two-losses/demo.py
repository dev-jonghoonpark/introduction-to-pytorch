import torch
from deep_kmeans import LATENT_SIZE, NUM_CLUSTERS, Decoder, Encoder, KMeans, compute_loss, load_data
from torch import nn

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
torch.manual_seed(42)
device = torch.device("cpu")
train_x, test_x, _ = load_data(device)

# demo는 1분 안에 끝나야 하므로 학습 6,000장, 테스트 2,000장만 쓴다
N_TRAIN, N_TEST, EPOCHS = 6000, 2000, 10
train_x, test_x = train_x[:N_TRAIN], test_x[:N_TEST]

encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)


@torch.no_grad()
def two_losses(x: torch.Tensor) -> tuple[float, float]:
    """compute_loss 안의 두 항을 따로 계산해 돌려준다."""
    latent = encoder(x)
    _, centroids = kmeans(latent)
    rec = nn.functional.mse_loss(decoder(latent), x).item()
    clt = nn.functional.mse_loss(latent, centroids).item()
    return rec, clt


print("1) 손실 = 복원 손실 + alpha × 군집 손실 (학습 전, 이미지 128장)")
x = train_x[:128]
rec, clt = two_losses(x)
print(f"   복원 손실 {rec:.4f}   군집 손실 {clt:.4f}")
for alpha in (0.0, 1e-3, 1.0):
    total = compute_loss(encoder, decoder, kmeans, x, alpha).item()
    print(
        f"   compute_loss(alpha={alpha:<5}) = {total:.4f}   직접 계산 {rec:.4f} + {alpha} × {clt:.4f} = {rec + alpha * clt:.4f}"
    )
print()

print("2) backward 한 번에 세 모듈이 모두 기울기를 받는다 (alpha=1.0)")
loss = compute_loss(encoder, decoder, kmeans, x, 1.0)
loss.backward()
for name, module in [("encoder", encoder), ("decoder", decoder), ("kmeans ", kmeans)]:
    norm = torch.cat([p.grad.flatten() for p in module.parameters()]).norm().item()
    print(f"   {name} 기울기 크기 {norm:.4f}")
moved = (kmeans.centroids.grad.norm(dim=1) > 0).sum().item()
print(
    f"   기울기를 받은 중심: {NUM_CLUSTERS}개 중 {moved}개  ← 6단계에서 본 대로 지금은 모든 점이 한 군집이다"
)
print("   → 디코더는 복원 손실에서만, 중심은 군집 손실에서만, 인코더는 양쪽에서 기울기를 받는다")
print()

print("3) alpha=0 이면 그냥 오토인코더다. 군집 손실을 끄고 학습하면 두 항은 어떻게 되나")
print(f"   (학습 {N_TRAIN:,}장, 테스트 {N_TEST:,}장, {EPOCHS} 에폭으로 줄여서 실행)")
params = [*encoder.parameters(), *decoder.parameters(), *kmeans.parameters()]
optimizer = torch.optim.Adam(params, lr=1e-3)
start = kmeans.centroids.detach().clone()
rec, clt = two_losses(test_x)
print(
    f"   에폭  0 | 복원 손실 {rec:.4f} | 군집 손실 {clt:7.2f} | 잠재 변수 최댓값 {encoder(test_x).max().item():6.2f}  ← 학습 전"
)
for epoch in range(EPOCHS):
    for idx in torch.randperm(N_TRAIN).split(128):
        loss = compute_loss(encoder, decoder, kmeans, train_x[idx], 0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch % 2 == 1:
        rec, clt = two_losses(test_x)
        print(
            f"   에폭 {epoch + 1:2d} | 복원 손실 {rec:.4f} | 군집 손실 {clt:7.2f} | 잠재 변수 최댓값 {encoder(test_x).max().item():6.2f}"
        )
print(
    f"   중심이 움직인 거리: {(kmeans.centroids.detach() - start).norm().item():.4f}  ← alpha=0 이면 중심은 기울기가 0이라 제자리"
)
print(
    "   → 복원만 시키면 잠재 변수는 0~1 에 놓인 중심과 상관없이 멀리 퍼진다. 군집 손실은 오히려 커진다"
)
print()

print("4) 두 항의 크기 비교 (위에서 학습한 오토인코더 기준)")
print(f"   {rec:10.4f}  ← 복원 손실")
for alpha in (1.0, 1e-3):
    print(f"   {alpha * clt:10.4f}  ← {alpha} × 군집 손실 (복원 손실의 {alpha * clt / rec:,.1f}배)")
print(
    "   → 그대로 더하면(alpha=1) 복원 손실은 있으나 마나다. 그래서 작은 alpha 를 곱한다. 1/1000 을 곱해도 아직 군집 쪽이 더 크다"
)

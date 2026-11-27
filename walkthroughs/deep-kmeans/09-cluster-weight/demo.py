import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from deep_kmeans import (
    LAMBDA,
    LATENT_SIZE,
    NUM_CLUSTERS,
    Decoder,
    Encoder,
    KMeans,
    cluster_acc,
    cluster_weight,
    load_data,
    predict,
    train_one_epoch,
)
from torch import nn

torch.set_num_threads(1)  # 작은 모델이라 스레드 하나가 오히려 빠르다
device = torch.device("cpu")
train_x, test_x, test_y = load_data(device)

print("1) cluster_weight: 에폭마다 군집 손실에 곱할 alpha (30 에폭, t1=5, t2=20 일 때)")
t1, t2 = 5, 20
schedule = [cluster_weight(epoch, t1, t2) for epoch in range(30)]
notes = {
    0: "  ← t1 까지는 가장 작은 값으로 고정",
    6: "  ← t1 다음 에폭도 같은 값이고",
    7: "  ← 그 뒤로 매 에폭 LAMBDA/15 씩 커진다",
    20: "  ← t2 부터 LAMBDA 로 고정",
}
for epoch in (0, 5, 6, 7, 10, 15, 19, 20, 29):
    print(f"   epoch {epoch:2d}: alpha = {schedule[epoch]:.2e}{notes.get(epoch, '')}")
print(
    f"   LAMBDA = {LAMBDA},  처음 값 = LAMBDA / (t2 - t1) = {LAMBDA / (t2 - t1):.2e}  (LAMBDA 의 1/{t2 - t1})"
)
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.plot(range(30), schedule, marker="o", markersize=3)
ax.axvline(t1, color="gray", linestyle=":")
ax.axvline(t2, color="gray", linestyle=":")
ax.text(t1, LAMBDA * 1.02, "t1", ha="center")
ax.text(t2, LAMBDA * 1.02, "t2", ha="center")
ax.set_xlabel("epoch")
ax.set_ylabel("alpha")
ax.set_ylim(0, LAMBDA * 1.15)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "schedule.png", dpi=100, bbox_inches="tight")
print("[[image:schedule]]")
print()

# demo는 1분 안에 끝나야 하므로 학습 3,000장, 테스트 2,000장, 12 에폭만 돈다
N_TRAIN, N_TEST, EPOCHS = 3000, 2000, 12
train_x, test_x, test_y = train_x[:N_TRAIN], test_x[:N_TEST], test_y[:N_TEST]
t1, t2 = EPOCHS // 6, EPOCHS * 2 // 3


def run(alpha_fn) -> dict:
    """같은 시드에서 alpha 를 주는 방식만 바꿔 학습하고 테스트 세트로 잰 값들을 돌려준다."""
    torch.manual_seed(42)
    encoder, decoder = Encoder(LATENT_SIZE), Decoder(LATENT_SIZE)
    kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)
    params = [*encoder.parameters(), *decoder.parameters(), *kmeans.parameters()]
    optimizer = torch.optim.Adam(params, lr=1e-3)
    for epoch in range(EPOCHS):
        train_one_epoch(encoder, decoder, kmeans, optimizer, train_x, alpha_fn(epoch))
    latents, y_pred = predict(encoder, kmeans, test_x)
    with torch.no_grad():
        rec = nn.functional.mse_loss(decoder(encoder(test_x)), test_x).item()
    return {
        "rec": rec,
        "spread": latents.std(axis=0).mean(),
        "used": (np.bincount(y_pred, minlength=NUM_CLUSTERS) > 0).sum(),
        "acc": cluster_acc(test_y, y_pred),
    }


print("2) alpha 를 주는 방식만 바꿔 같은 조건으로 학습한다")
print(
    f"   (학습 {N_TRAIN:,}장, 테스트 {N_TEST:,}장, {EPOCHS} 에폭으로 줄여서 실행. t1={t1}, t2={t2}, 시드 42)"
)
cases = [
    ("스케줄 (cluster_weight)", lambda epoch: cluster_weight(epoch, t1, t2)),
    ("처음부터 0.001 (=LAMBDA)", lambda epoch: LAMBDA),
    ("처음부터 0.1", lambda epoch: 0.1),
    ("처음부터 1.0", lambda epoch: 1.0),
]
for name, alpha_fn in cases:
    r = run(alpha_fn)
    print(
        f"   복원 손실 {r['rec']:.4f} | 잠재 변수 퍼짐 {r['spread']:.3f} | 쓰인 군집 {r['used']:2d} | 군집 정확도 {r['acc']:.3f}  ← {name}"
    )
print("   (잠재 변수 퍼짐 = 테스트 잠재 변수의 차원별 표준편차 평균)")
print(
    "   → 군집 손실을 처음부터 세게 걸수록 잠재 변수가 한 점으로 쪼그라들고, 군집이 나뉘지 않고, 복원도 나빠진다"
)
print(
    "   → 스케줄이 '처음부터 0.001'보다 낫다는 것은 이 작은 실험으로는 확인되지 않는다 (여기서는 뒤쪽 수치가 조금 더 좋다)"
)

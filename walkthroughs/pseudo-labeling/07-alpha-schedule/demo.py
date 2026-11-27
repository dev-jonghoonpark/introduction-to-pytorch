import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from pseudo_labeling import (
    ALPHA_MAX,
    EPOCHS,
    T1,
    T2,
    Net,
    alpha_schedule,
    load_data,
    make_loader,
    predict,
    train_one_epoch,
)

from ptintro import set_seed

print(f"1) 상수: EPOCHS={EPOCHS}, T1={T1} (EPOCHS의 20%), T2={T2} (EPOCHS의 70%), ALPHA_MAX={ALPHA_MAX}")
print()

print("2) alpha_schedule(epoch): 의사 라벨 손실에 곱할 값")
for epoch in (0, 6, 11, 12, 13, 18, 27, 36, 41, 42, 50, 59):
    alpha = alpha_schedule(epoch)
    if epoch < T1:
        note = "아직 의사 라벨을 쓰지 않는다"
    elif epoch < T2:
        note = f"({epoch} - {T1}) / ({T2} - {T1})"
    else:
        note = "최댓값"
    print(f"   에폭 {epoch:2d}: α = {alpha:.3f}  ← {note}")
zero = sum(alpha_schedule(e) == 0 for e in range(EPOCHS))
ramp = sum(0 < alpha_schedule(e) < ALPHA_MAX for e in range(EPOCHS))
full = sum(alpha_schedule(e) == ALPHA_MAX for e in range(EPOCHS))
print(f"   → {EPOCHS} 에폭 가운데 α=0 이 {zero} 에폭, 올라가는 구간이 {ramp} 에폭, α={ALPHA_MAX} 이 {full} 에폭")
print()

print("3) 왜 처음에는 0인가: 라벨 200장으로 학습하는 동안 모델의 예측이 얼마나 맞는지 잰다")
print("   (라벨 없는 데이터 앞 5,000장으로 잰다. demo를 짧게 하려고 줄였다)")
set_seed(0)
data = load_data()
x, truth = data.x_unlabeled[:5000], data.y_unlabeled_true[:5000]
model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
train_loader = make_loader(data.x_train, data.y_train, batch_size=128)

measured = {}  # 에폭 → (예측이 실제 정답과 같은 비율, 평균 확신도)
print("   에폭    α      예측이 정답과 같은 비율   틀린 예측(5,000장 중)   평균 확신도")
for epoch in range(EPOCHS):
    if epoch % 3 == 0 or epoch == EPOCHS - 1:  # 이 에폭을 시작할 때의 모델로 잰다
        confidence, guess = predict(model, x).max(dim=1)
        correct = (guess == truth).float().mean().item() * 100
        measured[epoch] = (correct, confidence.mean().item())
        if epoch % 6 == 0 or epoch == EPOCHS - 1:
            n_wrong = (guess != truth).sum().item()
            print(f"   {epoch:3d}   {alpha_schedule(epoch):.2f}          {correct:6.2f}%               {n_wrong:5,}장            {confidence.mean().item():.3f}")
    train_one_epoch(model, optimizer, train_loader)
print(f"   → 에폭 0의 모델은 예측 10개 중 9개가 틀린다. α가 오르기 시작하는 에폭 {T1}의 모델은 {measured[T1][0]:.1f}%가 맞는다")
print()

print("4) 그림: α(왼쪽 축)와 예측이 정답과 같은 비율(오른쪽 축)")
fig, ax1 = plt.subplots(figsize=(7, 3.6))
epochs_all = list(range(EPOCHS))
ax1.plot(epochs_all, [alpha_schedule(e) for e in epochs_all], color="tab:red", lw=2, label="alpha (weight of pseudo-label loss)")
ax1.axvline(T1, color="gray", ls=":", lw=1)
ax1.axvline(T2, color="gray", ls=":", lw=1)
ax1.text(T1 + 0.5, 0.92, f"T1={T1}", fontsize=8, color="gray")
ax1.text(T2 + 0.5, 0.05, f"T2={T2}", fontsize=8, color="gray")
ax1.set_xlabel("epoch")
ax1.set_ylabel("alpha", color="tab:red")
ax1.set_ylim(-0.05, 1.05)
ax2 = ax1.twinx()
ax2.plot(list(measured), [v[0] for v in measured.values()], color="tab:blue", marker="o", ms=3, label="pseudo-label accuracy (%)")
ax2.set_ylabel("predictions matching true labels (%)", color="tab:blue")
ax2.set_ylim(0, 100)
ax1.set_title("Trust pseudo labels only after the model has learned something", fontsize=10)
fig.tight_layout()
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "alpha_schedule.png", dpi=100)
print("[[image:alpha_schedule]]")

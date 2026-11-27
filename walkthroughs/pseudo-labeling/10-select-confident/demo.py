import contextlib
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from pseudo_labeling import (
    THRESHOLD,
    load_data,
    predict,
    report_pseudo_labels,
    select_pseudo_labels,
    train_baseline,
)

from ptintro import MODEL_DIR, set_seed

set_seed(0)
device = torch.device("cpu")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
data = load_data()
truth = data.y_unlabeled_true  # 채점에만 쓴다

print("1) 기준 모델을 60 에폭 학습한다 (5단계와 같은 학습이라 기록은 생략)")
with contextlib.redirect_stdout(io.StringIO()):
    baseline, test_acc = train_baseline(data, device)
print(f"   평가 정확도 {test_acc:.2f}%")
print()

print("2) 라벨 없는 58,800장을 전부 예측한다")
probs = predict(baseline, data.x_unlabeled)
confidence, guess = probs.max(dim=1)
correct = guess == truth
print(f"   predict → {tuple(probs.shape)},  확신도(max) {tuple(confidence.shape)},  예측 라벨(argmax) {tuple(guess.shape)}")
print(f"   예측이 실제 정답과 같은 비율 {correct.float().mean().item() * 100:.2f}%  ← 전부 의사 라벨로 쓰면 {(~correct).sum().item():,}장이 틀린 라벨이다")
print(f"   평균 확신도 {confidence.mean().item():.3f}  ← 정답률보다 높다. 모델은 실제보다 자신만만하다")
print()

print("3) 확신도 구간별로 나눠 보면")
print("   확신도 구간      장수       정답과 같은 비율")
edges = [0.0, 0.5, 0.7, 0.9, 0.99, 0.999, 1.01]
names = ["0.0  ~ 0.5", "0.5  ~ 0.7", "0.7  ~ 0.9", "0.9  ~ 0.99", "0.99 ~ 0.999", "0.999 ~ 1.0"]
for name, lo, hi in zip(names, edges[:-1], edges[1:]):
    mask = (confidence >= lo) & (confidence < hi)
    print(f"   {name:<13}  {mask.sum().item():7,}장      {correct[mask].float().mean().item() * 100:6.2f}%")
print("   → 확신도가 높은 구간일수록 정답과 같은 비율도 높다. 확신도를 기준으로 고를 근거가 이것이다")
print("   → 다만 확신도와 정답률이 같지는 않다. 확신도 0.9~0.99인 예측은 75.84%만 맞는다")
print()

print("4) 기준(threshold)을 바꿔 가며 '확신도 >= threshold' 인 것만 남기면")
print("   threshold   남는 장수            남은 것의 정답 일치율   그 안의 틀린 라벨")
for threshold in (0.0, 0.5, 0.9, 0.99, 0.999, 0.9999):
    keep = confidence >= threshold  # select_pseudo_labels 가 돌려주는 마스크와 같은 계산
    n = keep.sum().item()
    n_wrong = (~correct[keep]).sum().item()
    mark = "  ← THRESHOLD" if threshold == THRESHOLD else ""
    print(f"   {threshold:<9}   {n:6,}장 ({n / len(keep) * 100:5.1f}%)        {100 - n_wrong / n * 100:6.2f}%            {n_wrong:5,}장{mark}")
print("   → 기준을 올리면 라벨은 깨끗해지고 장수는 준다. 둘을 맞바꾸는 것이다")
print()

print(f"5) select_pseudo_labels(baseline, x_unlabeled, {THRESHOLD}) 와 report_pseudo_labels")
pseudo, selected = select_pseudo_labels(baseline, data.x_unlabeled, THRESHOLD)
print(f"   돌려받은 것: 예측 라벨 {tuple(pseudo.shape)} {pseudo.dtype}, 채택 마스크 {tuple(selected.shape)} {selected.dtype}")
print(f"   2)에서 직접 구한 것과 같은가: 예측 라벨 {torch.equal(pseudo, guess)}, 마스크 {torch.equal(selected, confidence >= THRESHOLD)}")
print("   report_pseudo_labels(pseudo, selected, y_unlabeled_true) 의 출력:")
report_pseudo_labels(pseudo, selected, truth)
n_selected = selected.sum().item()
n_wrong = (pseudo[selected] != truth[selected]).sum().item()
print(f"   → 진짜 라벨 200장 옆에 의사 라벨 {n_selected:,}장이 생겼다 ({n_selected // 200}배). 그중 {n_wrong:,}장은 틀린 라벨이다")
print()

print("6) 채택한 것의 숫자별 장수와 정답 일치율")
print("   숫자   그 숫자인 이미지   그 숫자로 채택   비율      채택한 것의 정답 일치율")
for cls in range(10):
    picked = selected & (pseudo == cls)
    n_cls = (truth == cls).sum().item()
    acc = (truth[picked] == cls).float().mean().item() * 100
    print(f"    {cls}        {n_cls:5,}장         {picked.sum().item():5,}장      {picked.sum().item() / n_cls * 100:5.1f}%        {acc:6.2f}%")
print("   → 고르게 뽑히지 않는다. 6은 그 숫자인 이미지 수의 87.6%만큼 뽑히고 4는 55.5%만큼만 뽑힌다")
print()

print("7) 확신도 0.99 이상인데 틀린 것들 (확신도가 높은 순서로 8장)")
wrong_idx = (selected & (pseudo != truth)).nonzero().flatten()
wrong_idx = wrong_idx[confidence[wrong_idx].argsort(descending=True)[:8]]
for i in wrong_idx.tolist():
    print(f"   모델의 답 {pseudo[i].item()} (확신도 {confidence[i].item():.4f})   실제 정답 {truth[i].item()}")
fig, axes = plt.subplots(1, 8, figsize=(8, 1.5))
for ax, i in zip(axes, wrong_idx.tolist()):
    ax.imshow(data.x_unlabeled[i, 0], cmap="gray")
    ax.set_title(f"pred {pseudo[i].item()} / true {truth[i].item()}", fontsize=8)
    ax.axis("off")
fig.tight_layout()
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "confident_but_wrong.png", dpi=100)
print("[[image:confident_but_wrong]]")

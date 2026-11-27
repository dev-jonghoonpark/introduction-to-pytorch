import contextlib
import io

import pseudo_labeling as pl
import torch

from ptintro import MODEL_DIR, set_seed

# demo는 1분 안에 끝나야 해서 60 에폭 대신 30 에폭만 돌고(9단계 demo와 같다),
# 라벨 없는 데이터도 앞 20,000장만 쓴다.
pl.EPOCHS = 30
pl.T1, pl.T2 = int(pl.EPOCHS * 0.2), int(pl.EPOCHS * 0.7)

set_seed(0)
device = torch.device("cpu")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
data = pl.load_data()
data.x_unlabeled, data.y_unlabeled_true = data.x_unlabeled[:20000], data.y_unlabeled_true[:20000]

print(f"※ 이 demo는 에폭을 60 → {pl.EPOCHS}으로, 라벨 없는 데이터를 58,800 → {len(data.x_unlabeled):,}장으로 줄여서 돌린다.")
print("  아래 숫자는 '짧게 돌린 결과'다. 줄이지 않은 전체 실행 기록은 12단계에 있다.")
print()

print(f"1) 기준 모델 {pl.EPOCHS} 에폭 (9단계 demo의 기준 모델과 같은 학습이라 기록은 생략)")
with contextlib.redirect_stdout(io.StringIO()):
    baseline, baseline_acc = pl.train_baseline(data, device)
print(f"   평가 정확도 {baseline_acc:.2f}%")
before = {k: v.clone() for k, v in baseline.state_dict().items()}
print()

print("2) 방법 2: train_offline_pseudo(baseline, data, device)")
print("   (맨 위 두 줄은 report_pseudo_labels 가, 그 아래는 fit 이 찍는다)")
offline_acc = pl.train_offline_pseudo(baseline, data, device)
print(f"   평가 정확도 {offline_acc:.2f}%")
print()

print("3) baseline 은 건드리지 않는다")
same = all(torch.equal(before[k], v) for k, v in baseline.state_dict().items())
print(f"   학습이 끝난 뒤에도 baseline 의 가중치는 그대로인가: {same}  ← 가중치를 복사한 새 모델로 이어서 학습했다")
print()

print(f"4) 대조: 기준 모델에서 의사 라벨 없이 라벨 200장만으로 {pl.EPOCHS} 에폭 더 학습하면")
print("   (방법 2는 기준 모델에서 이어서 학습하므로, 좋아진 것이 '더 오래 학습해서'인지 가려야 한다)")
set_seed(0)
longer = pl.Net().to(device)
longer.load_state_dict(baseline.state_dict())
with contextlib.redirect_stdout(io.StringIO()):
    longer_acc = pl.fit(longer, data, MODEL_DIR / "mnist_pseudo_demo_longer.pth")
print(f"   평가 정확도 {longer_acc:.2f}%")
print()

n_test = len(data.x_test)
print(f"5) 비교 (시드 하나, 라벨 없는 데이터 {len(data.x_unlabeled):,}장)")
print(f"   기준: 라벨 데이터만 {pl.EPOCHS} 에폭                          {baseline_acc:.2f}%")
print(f"   대조: 기준에서 라벨 데이터만 {pl.EPOCHS} 에폭 더               {longer_acc:.2f}%   (기준 대비 {longer_acc - baseline_acc:+.2f}%p)")
print(f"   방법 2: 기준에서 의사 라벨을 더해 {pl.EPOCHS} 에폭 더          {offline_acc:.2f}%   (기준 대비 {offline_acc - baseline_acc:+.2f}%p, 대조 대비 {offline_acc - longer_acc:+.2f}%p)")
print(f"   방법 2와 대조의 차이 {abs(offline_acc - longer_acc):.2f}%p는 평가 {n_test:,}장 가운데 {round(abs(offline_acc - longer_acc) / 100 * n_test)}장이다")

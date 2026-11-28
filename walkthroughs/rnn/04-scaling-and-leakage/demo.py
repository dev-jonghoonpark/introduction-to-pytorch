import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import FEATURES, load_kospi, read_kospi
from sklearn.preprocessing import MinMaxScaler

from ptintro import DATA_DIR

L, N_TRAIN = 5, 200
N_TRAIN_ROWS = N_TRAIN + L  # 학습 샘플 200개가 쓰는 날짜는 앞의 205일
dates = pd.read_csv(DATA_DIR / "kospi.csv")["Date"].to_numpy()
x_raw, y_raw = read_kospi()
close = y_raw[:, 0]

print("1) MinMaxScaler 가 하는 일: (값 - 최솟값) / (최댓값 - 최솟값)")
lo, hi = close[:N_TRAIN_ROWS].min(), close[:N_TRAIN_ROWS].max()
print(
    f"   학습 구간(앞 {N_TRAIN_ROWS}일) 종가의 최솟값 {lo:.2f}, 최댓값 {hi:.2f}, 폭 {hi - lo:.2f}"
)
scaler = MinMaxScaler().fit(y_raw[:N_TRAIN_ROWS])
for v in (lo, 2100.0, hi):
    by_hand = (v - lo) / (hi - lo)
    print(
        f"   종가 {v:8.2f} → 직접 계산 {by_hand:.4f}, scaler.transform {scaler.transform([[v]])[0, 0]:.4f}"
    )
print(f"   → 0~1 눈금에서 0.01 은 {0.01 * (hi - lo):.1f} 포인트다")
print()

print("2) load_kospi() 의 결과: 학습 구간은 모든 값이 0~1 이다")
data = load_kospi(L, N_TRAIN)
print("   특징        학습 최솟값 ~ 최댓값    테스트 최솟값 ~ 최댓값")
for j, name in enumerate(FEATURES):
    tr, te = data.x_train[:, :, j], data.x_test[:, :, j]
    print(
        f"   {name:<6}      {tr.min():.3f} ~ {tr.max():.3f}          {te.min():+.3f} ~ {te.max():+.3f}"
    )
tr, te = data.y_train, data.y_test
print(f"   정답        {tr.min():.3f} ~ {tr.max():.3f}          {te.min():+.3f} ~ {te.max():+.3f}")
print("   → 거래량과 가격이 같은 크기가 됐다")
print("   → 테스트 구간은 0 아래로도, 1 위로도 나간다. 학습 구간에 없던 값이 나왔다는 뜻이다")
print()

print("3) 전체 데이터로 fit 하면 무엇이 새는가")
i_min, i_max = int(close.argmin()), int(close.argmax())
print(f"   전체 {len(close)}일의 최솟값 {close[i_min]:.2f}: {i_min}번째 날 {dates[i_min]}")
print(f"   전체 {len(close)}일의 최댓값 {close[i_max]:.2f}: {i_max}번째 날 {dates[i_max]}")
print(f"   학습 구간은 0~{N_TRAIN_ROWS - 1}번째 날({dates[N_TRAIN_ROWS - 1]}까지)이다")
print("   → 최솟값도 최댓값도 테스트 구간의 날짜다. 전체로 fit 하면 학습 데이터를 만드는 데")
print("     '2020년 3월에 1,457까지 떨어지고 그 뒤 2,443까지 오른다'는 미래의 정보가 쓰인다")
leaky = MinMaxScaler().fit(y_raw)
tr_leak = leaky.transform(y_raw[L:N_TRAIN_ROWS])
te_leak = leaky.transform(y_raw[N_TRAIN_ROWS:])
print("                         학습 정답의 범위     테스트 정답의 범위")
print(
    f"   학습 구간으로만 fit     {tr.min():.3f} ~ {tr.max():.3f}      {te.min():+.3f} ~ {te.max():+.3f}"
)
print(
    f"   전체로 fit (누수)       {tr_leak.min():.3f} ~ {tr_leak.max():.3f}      {te_leak.min():+.3f} ~ {te_leak.max():+.3f}"
)
print("   → 누수가 있으면 학습 정답이 0.46~0.80 사이에만 몰린다. 눈금 자체가")
print("     '아래로 한참, 위로 조금 더 갈 자리가 있다'고 알려 주고 있다")
print()

print("4) 되돌리기: y_scaler.inverse_transform")
back = data.y_scaler.inverse_transform(data.y_train[:3].numpy())
print("   정규화된 정답 앞 3개:", " ".join(f"{v:.4f}" for v in data.y_train[:3, 0].tolist()))
print("   되돌린 값           :", " ".join(f"{v:.2f}" for v in back[:, 0]))
print("   원래 종가 y[5:8]    :", " ".join(f"{v:.2f}" for v in close[L : L + 3]))
print("   → 모델은 0~1 눈금으로 예측한다. 지수 포인트로 읽으려면 이 스케일러로 되돌린다")
print()

print("5) 정규화된 종가와 학습 | 테스트 경계")
scaled = data.y_scaler.transform(y_raw)[:, 0]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(scaled)
ax.axhspan(0, 1, color="tab:green", alpha=0.12, label="range seen in training (0~1)")
ax.axvline(N_TRAIN_ROWS, color="gray", linestyle=":", label="train | test")
ax.set_xlabel("trading day")
ax.set_ylabel("scaled close")
ax.legend(loc="lower left", fontsize=8)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "scaled.png", dpi=100, bbox_inches="tight")
print("[[image:scaled]]")
outside = np.mean((te.numpy() < 0) | (te.numpy() > 1))
print(f"   → 테스트 정답 {len(te)}개 가운데 {outside:.0%}가 초록 띠(학습 때 본 범위) 밖에 있다")

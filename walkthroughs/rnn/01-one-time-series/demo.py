import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import FEATURES, TARGET, read_kospi

from ptintro import DATA_DIR

print("1) read_kospi(): 표 한 장을 입력 x 와 정답 y 로 나눠 읽는다")
x, y = read_kospi()
print(f"   x 모양: {x.shape}  ← (날 수, 특징 수)  특징 = {FEATURES}")
print(f"   y 모양: {y.shape}  ← (날 수, 1)       정답 = {TARGET}")
print()

dates = pd.read_csv(DATA_DIR / "kospi.csv")["Date"].to_numpy()
print("2) 한 줄이 하루다. 위에서 아래로 날짜순이다")
print("   번호  날짜          시가      고가      저가       거래량  |     종가")
for i in (0, 1, 2, 3, 4, 5, len(x) - 1):
    if i == len(x) - 1:
        print("    ...")
    o, h, low, v = x[i]
    print(f"   {i:4d}  {dates[i]}  {o:8.2f}  {h:8.2f}  {low:8.2f}  {v:10,.0f}  | {y[i, 0]:8.2f}")
print(f"   → {dates[0]} 부터 {dates[-1]} 까지 거래일 {len(x)}일")
print()

print("3) 풀 문제: 앞의 5일(0~4번)의 x 를 보고 그다음 날(5번)의 종가를 맞힌다")
print(f"   입력: x[0:5]  모양 {x[0:5].shape}  ← 5일 × 특징 4개 = 숫자 20개")
print(f"   정답: y[5]    = {y[5, 0]:.2f}  ← 숫자 1개")
print("   → 입력에 종가는 없다. 시가·고가·저가·거래량만 보고 종가를 맞혀야 한다")
print()

print("4) 종가는 하루에 얼마나 움직이나")
close = y[:, 0]
change = np.abs(np.diff(close))
print(f"   종가의 범위            : {close.min():.2f} ~ {close.max():.2f}")
print(
    f"   전날 대비 변화(절댓값)  : 평균 {change.mean():.1f}, 중앙값 {np.median(change):.1f}, 최대 {change.max():.1f} 포인트"
)
print("   → 예측 오차를 볼 때 기준으로 삼을 숫자다. 하루에 보통 10~20포인트 움직인다")
print()

print("5) 특징마다 숫자의 크기가 다르다")
print("   특징        최솟값        최댓값")
for j, name in enumerate(FEATURES):
    print(f"   {name:<6}  {x[:, j].min():12,.2f}  {x[:, j].max():12,.2f}")
print("   → 거래량은 수십만~수백만, 가격은 2천 안팎이다. 4단계에서 이 차이를 없앤다")
print()

print("6) 종가를 날짜순으로 그리면")
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(close)
ax.set_xlabel("trading day")
ax.set_ylabel("KOSPI close")
ax.set_title(f"KOSPI close, {dates[0]} ~ {dates[-1]}")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "close.png", dpi=100, bbox_inches="tight")
print("[[image:close]]")
lowest = int(close.argmin())
print(f"   → {lowest}번째 날({dates[lowest]})에 {close[lowest]:.2f}까지 떨어졌다가 다시 오른다")

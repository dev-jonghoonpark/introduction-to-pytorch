import numpy as np
import pandas as pd
from _common import FEATURES, load_kospi

from ptintro import DATA_DIR

L, N_TRAIN = 5, 200
dates = pd.read_csv(DATA_DIR / "kospi.csv")["Date"].to_numpy()

print(f"1) load_kospi(sequence_length={L}, n_train={N_TRAIN})")
data = load_kospi(L, N_TRAIN)
print(f"   학습   x {tuple(data.x_train.shape)}  y {tuple(data.y_train.shape)}")
print(f"   테스트 x {tuple(data.x_test.shape)}  y {tuple(data.y_test.shape)}")
print(f"   input_size = {data.input_size}  ← 특징 수. 모델을 만들 때 쓴다")
n_all = len(data.x_train) + len(data.x_test)
print(f"   → 윈도 {n_all}개를 앞 {len(data.x_train)}개와 뒤 {len(data.x_test)}개로 잘랐다")
print()

print("2) 정답의 날짜로 보면: 학습은 과거, 테스트는 그 뒤다")
# i번째 샘플의 정답은 (i + L)번째 날이다
print(f"   학습 정답  : {dates[L]} ~ {dates[N_TRAIN + L - 1]}  ({N_TRAIN}일)")
print(f"   테스트 정답: {dates[N_TRAIN + L]} ~ {dates[-1]}  ({len(data.x_test)}일)")
print("   → 모델을 실제로 쓸 때와 같은 조건이다. 과거로 배우고, 본 적 없는 미래를 맞힌다")
print()

print("3) 무작위로 섞어서 나누면 왜 안 되나")
rng = np.random.default_rng(0)
perm = rng.permutation(n_all)
train_idx, test_idx = set(perm[:N_TRAIN].tolist()), perm[N_TRAIN:]
has_neighbor = sum((i - 1 in train_idx) or (i + 1 in train_idx) for i in test_idx)
both = sum((i - 1 in train_idx) and (i + 1 in train_idx) for i in test_idx)
print(f"   섞어서 나눈 테스트 샘플 {len(test_idx)}개 가운데")
print(
    f"     바로 옆 샘플(4일이 겹친다)이 학습에 들어 있는 것: {has_neighbor}개 ({has_neighbor / len(test_idx):.0%})"
)
print(f"     앞뒤 샘플이 모두 학습에 들어 있는 것             : {both}개")
print("   → 테스트 문제의 입력 대부분과 전날·다음 날의 정답을 학습 때 이미 본 셈이 된다")
by_time = sum((i - 1 < N_TRAIN) for i in range(N_TRAIN, n_all))
print(f"   시간 순서로 나눈 경우: 옆 샘플이 학습에 있는 테스트 샘플은 경계의 {by_time}개뿐이다")
print()

print("4) 지금은 값이 원래 크기 그대로다")
print("   특징        학습 구간 최솟값 ~ 최댓값")
for j, name in enumerate(FEATURES):
    col = data.x_train[:, :, j]
    print(f"   {name:<6}  {col.min().item():12,.2f} ~ {col.max().item():12,.2f}")
print(f"   정답    {data.y_train.min().item():12,.2f} ~ {data.y_train.max().item():12,.2f}")
print("   → 거래량이 가격보다 수백 배 크다. 이대로 신경망에 넣으면 거래량이 계산을 지배한다")

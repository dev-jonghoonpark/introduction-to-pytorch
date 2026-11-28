import numpy as np
import torch
from _common import make_windows, read_kospi

print("1) 작은 예: 10일짜리 시계열을 길이 3인 윈도로 자르기")
toy_x = np.arange(10, dtype=np.float64).reshape(10, 1)  # 특징 1개. 값이 곧 날짜 번호다
toy_y = toy_x * 100  # 정답은 날짜 번호 × 100
x_seq, y_seq = make_windows(toy_x, toy_y, sequence_length=3)
print(f"   x: {toy_x.shape} → {tuple(x_seq.shape)}   y: {toy_y.shape} → {tuple(y_seq.shape)}")
print("   샘플   입력(며칠째)   정답(며칠째)")
for i in range(len(x_seq)):
    days = [int(v) for v in x_seq[i, :, 0]]
    print(f"     {i}     {days}        {int(y_seq[i, 0]) // 100}")
print("   → 한 칸씩 밀면서 자른다. 정답은 항상 윈도 바로 다음 날이다")
print(f"   → 10일에서 샘플이 {len(x_seq)}개 나온다 (10 - 3). 앞의 3일은 정답이 될 수 없기 때문이다")
print()

print("2) KOSPI 를 길이 5로 자르기: make_windows(x, y, 5)")
x, y = read_kospi()
x_seq, y_seq = make_windows(x, y, sequence_length=5)
print(f"   자르기 전 x {x.shape}, y {y.shape}")
print(f"   자른 뒤   x {tuple(x_seq.shape)}  ← (샘플 수, 시퀀스 길이, 특징 수)")
print(f"             y {tuple(y_seq.shape)}     ← (샘플 수, 1)")
print(f"   dtype: {x_seq.dtype}  ← 넘파이 float64 를 파이토치 기본형 float32 텐서로 바꿨다")
print()

print("3) 0번 샘플이 정말 0~4번째 날과 5번째 날인가")
same_x = torch.equal(x_seq[0], torch.tensor(x[0:5], dtype=torch.float32))
same_y = y_seq[0, 0].item() == np.float32(y[5, 0])
print(f"   x_seq[0] == x[0:5] : {same_x}")
print(f"   y_seq[0] == y[5]   : {same_y}   (y[5] = {y[5, 0]:.2f})")
print()

print("4) 이웃한 샘플은 4일이 겹친다")
print(f"   x_seq[0] 의 뒤 4일 == x_seq[1] 의 앞 4일 : {torch.equal(x_seq[0, 1:], x_seq[1, :-1])}")
print("   0번 샘플의 시가:", " ".join(f"{v:8.2f}" for v in x_seq[0, :, 0].tolist()))
print("   1번 샘플의 시가:", " ".join(f"{v:8.2f}" for v in x_seq[1, :, 0].tolist()))
print("   → 샘플끼리 내용이 많이 겹친다. 3단계에서 학습용과 테스트용을 나눌 때 이 점이 문제가 된다")
print()

print("5) 한 샘플을 꺼내면")
print(f"   x_seq[0] 모양 {tuple(x_seq[0].shape)}  ← 5일 × 특징 4개. 행이 하루, 열이 특징이다")
print(f"   x_seq[0][2] 모양 {tuple(x_seq[0][2].shape)}  ← 그중 셋째 날의 특징 4개")

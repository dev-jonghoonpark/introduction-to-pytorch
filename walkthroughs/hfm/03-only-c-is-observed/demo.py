import torch
from mat_to_numpy import load_data

print("1) load_data(): 학습에 쓸 텐서 세 개와 평가용 원본")
txy_data, c_data, txy_eqns, fields = load_data()
print(f"   txy_data : {tuple(txy_data.shape)}  ← 농도를 잰 곳 (t, x, y)")
print(f"   c_data   : {tuple(c_data.shape)}  ← 그곳의 농도 c")
print(f"   txy_eqns : {tuple(txy_eqns.shape)}  ← 방정식을 따질 곳 (t, x, y). 짝이 되는 정답이 없다")
print(f"   fields   : {list(fields)}  ← load_mat() 결과 그대로. 채점용")
print(f"   행 수 = 고른 점 100,000개 × 시각 11개 = {100_000 * 11:,}")
print()

print("2) 작은 예: 점 3개만 고르면 (num_samples=3)")
small_txy, small_c, small_eqns, _ = load_data(num_samples=3)
print(f"   txy_data {tuple(small_txy.shape)}, c_data {tuple(small_c.shape)}")
print("        t       x       y   |    c")
for row, c in zip(small_txy[:13].tolist(), small_c[:13, 0].tolist()):
    print(f"   {row[0]:6.2f}  {row[1]:6.3f}  {row[2]:6.3f}   | {c:.3f}")
print("   → 앞의 11행은 같은 점(x, y 가 같다)을 11개 시각에서 본 것이고, 12행째부터 다음 점이다")
print()

print("3) 관측점과 방정식 점은 따로 뽑는다")
print(f"   관측점 3개의 x 좌표   : {[round(v, 3) for v in small_txy[::11, 1].tolist()]}")
print(f"   방정식 점 3개의 x 좌표: {[round(v, 3) for v in small_eqns[::11, 1].tolist()]}")
print(
    "   → 두 묶음은 서로 다른 점이다. 방정식 점에서는 농도를 쓰지 않으므로 관측점과 같을 필요가 없다"
)
print()

print("4) 같은 seed 면 같은 점이 뽑힌다")
again, _, _, _ = load_data()
print(f"   load_data() 를 다시 불러 txy_data 가 같은가: {torch.equal(txy_data, again)}")
other, _, _, _ = load_data(seed=1)
print(f"   seed=1 로 부르면 같은가: {torch.equal(txy_data, other)}")
print()

print("5) 학습 텐서에 속도와 압력은 없다")
print("   txy_data 의 열 3개 = (t, x, y), c_data 의 열 1개 = (c)")
print("   u, v, p 는 fields 안에만 있고, 학습 루프는 fields 를 채점할 때만 쓴다")

import torch
from mat_to_numpy import load_data, snapshot
from train import build_model, last_snapshot_errors, train
from utils import field_errors

torch.manual_seed(0)
device = torch.device("cpu")
txy_data, c_data, txy_eqns, fields = load_data()
print()
model = build_model(txy_data, device)

print("1) last_snapshot_errors(model, fields): 마지막 시각의 상대 오차를 한 줄로")
before = last_snapshot_errors(model, fields)
print(f"   학습 전  {before}")
print(
    "   → 5단계에서 본 값과 같다. p 만 1.563 에서 1.000 으로 달라졌다(9단계에서 평균을 맞추게 했다)"
)
print()

ITERATIONS, BATCH = 30, 500
print(f"2) {ITERATIONS}회 학습 (배치 {BATCH}. 완성본 기본값은 300회, 배치 2,000)")
history = train(model, txy_data, c_data, txy_eqns, iterations=ITERATIONS, batch_size=BATCH, lr=1e-3)
after = last_snapshot_errors(model, fields)
print()

print("3) 손실과 오차를 나란히")
first = history["data"][0] + history["eqns"][0]
last = history["data"][-1] + history["eqns"][-1]
print(f"   손실     {first:.3e} → {last:.3e}  ({first / last:.0f}분의 1)")
print(f"   학습 전  {before}")
print(f"   학습 후  {after}")
print("   → 손실은 크게 줄었고 c 의 오차도 줄었다. u, v, p 의 오차는 줄지 않았다")
print()

print("4) 모델이 낸 값이 어떻게 생겼나 (마지막 시각, 점 120,000개)")
inputs, targets = snapshot(fields, -1)
_, pred = field_errors(model, inputs, targets)
print("        예측 평균   예측 표준편차  |  정답 평균   정답 표준편차")
for i, name in enumerate("cuvp"):
    print(
        f"   {name}:  {pred[:, i].mean().item():8.3f}     {pred[:, i].std().item():8.3f}    | {targets[:, i].mean().item():8.3f}     {targets[:, i].std().item():8.3f}"
    )
print("   → 예측한 u, v, p 는 표준편차가 정답보다 훨씬 작다. 무늬가 없는 거의 평평한 값이다")
print(
    "   → 10단계에서 본 '아무것도 흐르지 않는 상태'에 가깝다. 방정식 손실은 작지만 실제 유동은 아니다"
)
print("   (p 의 예측 평균이 정답과 같은 것은 field_errors 가 평균을 맞춰 준 결과다)")

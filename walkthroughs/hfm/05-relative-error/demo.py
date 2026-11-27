import torch
from mat_to_numpy import load_data, load_mat, snapshot
from utils import PINN, field_errors, relative_error

torch.manual_seed(0)
fields = load_mat()
inputs, targets = snapshot(fields, -1)  # 마지막 시각
u = targets[:, 1]

print("1) relative_error(예측, 정답): 마지막 시각의 속도 u 로 감 잡기")
print(f"   u 의 평균 {u.mean().item():.3f}, 표준편차 {u.std().item():.3f}  (점 {len(u):,}개)")
cases = [
    ("정답 그대로", u),
    ("정답 + 잡음(표준편차 0.03)", u + 0.03 * torch.randn_like(u)),
    ("모든 점에서 u 의 평균", torch.full_like(u, u.mean().item())),
    ("모든 점에서 0", torch.zeros_like(u)),
    ("부호를 뒤집은 값", -u),
]
for label, pred in cases:
    print(f"   {label:24s} → {relative_error(pred, u):.3f}")
print("   → 0 이면 완벽, 1 이면 '평균만 맞히는' 수준, 1 보다 크면 평균도 못 맞힌 것이다")
print()

print("2) 평균제곱오차와 무엇이 다른가")
mse = torch.mean((torch.zeros_like(u) - u) ** 2).item()
print(f"   '모든 점에서 0' 의 MSE {mse:.3f} = RMS 오차 {mse**0.5:.3f}²")
print(
    f"   상대 오차 = RMS 오차 {mse**0.5:.3f} ÷ 정답의 표준편차 {u.std(correction=0).item():.3f} = {mse**0.5 / u.std(correction=0).item():.3f}"
)
print("   → 물리량마다 값의 크기가 달라도 같은 눈금으로 비교할 수 있다")
print()

print("3) field_errors(model, inputs, targets): 학습하지 않은 모델을 채점")
txy_data, c_data, txy_eqns, _ = load_data()
torch.manual_seed(0)
model = PINN(mean=txy_data.mean(dim=0), std=txy_data.std(dim=0))
errors, pred = field_errors(model, inputs, targets)
print(f"   inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)} → pred {tuple(pred.shape)}")
print("        상대 오차   예측 평균   정답 평균   정답 표준편차")
for i, name in enumerate("cuvp"):
    print(
        f"   {name}:  {errors[name]:7.3f}    {pred[:, i].mean().item():8.3f}   {targets[:, i].mean().item():8.3f}    {targets[:, i].std().item():8.3f}"
    )
print("   → 예측이 0 근처라서, 평균이 0 에서 먼 물리량일수록 오차가 크다")
print("   → c 는 표준편차가 0.096 으로 작아서, 평균을 0.88 만큼 놓친 것이 9배로 계산된다")
print()

print("4) field_errors 는 기울기를 만들지 않고 모델을 eval 모드로 둔다")
print(f"   pred.requires_grad = {pred.requires_grad},  model.training = {model.training}")

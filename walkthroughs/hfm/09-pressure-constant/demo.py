import math

import torch
from torch import nn
from utils import REYNOLDS, field_errors, navier_stokes_2d, relative_error

torch.manual_seed(0)


class Flow(nn.Module):
    """8단계에서 쓴 테일러-그린 와류를 '모델'처럼 부를 수 있게 감쌌다. 압력에만 상수 offset 을 더한다."""

    def __init__(self, offset=0.0):
        super().__init__()
        self.offset = nn.Parameter(
            torch.tensor(offset)
        )  # field_errors 가 장치를 알아내려면 파라미터가 하나는 있어야 한다

    def forward(self, txy):
        t, x, y = txy.unbind(dim=1)
        decay = torch.exp(-2 * t / REYNOLDS)
        u = torch.cos(x) * torch.sin(y) * decay
        v = -torch.sin(x) * torch.cos(y) * decay
        p = -0.25 * (torch.cos(2 * x) + torch.cos(2 * y)) * decay**2 + self.offset
        c = 0.5 + 0.3 * torch.cos(x) * torch.cos(y) * torch.exp(-2 * t / 100)
        return torch.stack([c, u, v, p], dim=1)


def rms(e):
    return e.pow(2).mean().sqrt().item()


scale = torch.tensor([10.0, 2 * math.pi, 2 * math.pi])
txy = (torch.rand(5000, 3) * scale).requires_grad_(True)
truth, shifted = Flow(0.0), Flow(3.0)

print("1) 압력에 상수 3 을 더해도 방정식 잔차는 같다")
e_truth = navier_stokes_2d(truth(txy), txy)
e_shift = navier_stokes_2d(shifted(txy), txy)
for name, a, b in zip(("e1", "e2", "e3", "e4"), e_truth, e_shift):
    print(
        f"   {name}: p 일 때 RMS {rms(a):.1e},  p + 3 일 때 RMS {rms(b):.1e},  두 잔차의 가장 큰 차이 {(a - b).abs().max().item():.1e}"
    )
print("   → 식에 p 는 p_x, p_y 로만 나온다. 상수는 미분하면 사라진다")
print(
    "   → 방정식만으로는 p 와 p + 3 을 구별할 수 없다. 학습된 모델의 압력도 '어떤 상수'만큼 떠 있을 수 있다"
)
print()

print("2) 그대로 채점하면 억울하다")
inputs = txy.detach()
with torch.no_grad():
    targets = truth(inputs)
    pred = shifted(inputs)
raw = relative_error(pred[:, 3], targets[:, 3])
print(
    f"   정답 p 의 표준편차 {targets[:, 3].std().item():.3f}, 예측은 모양이 똑같고 3 만큼 떠 있다"
)
print(f"   relative_error(p + 3, p) = {raw:.2f}  ← 모양은 완벽한데 오차는 3 ÷ 표준편차")
print()

print("3) field_errors: 압력은 평균을 정답에 맞춘 뒤 잰다")
errors, fixed = field_errors(shifted, inputs, targets)
print(
    f"   옮기기 전 예측 p 의 평균 {pred[:, 3].mean().item():.3f}, 정답 p 의 평균 {targets[:, 3].mean().item():.3f}"
)
print(f"   옮긴 뒤 예측 p 의 평균   {fixed[:, 3].mean().item():.3f}")
print("   상대 오차  " + "  ".join(f"{k} {v:.4f}" for k, v in errors.items()))
print("   → p 의 오차가 0 이 됐다. c, u, v 는 건드리지 않는다")
print()

print("4) 모양이 틀린 압력은 평균을 맞춰도 오차가 남는다")
with torch.no_grad():
    wrong = targets.clone()
    wrong[:, 3] = -targets[:, 3] + 3.0  # 무늬를 뒤집고 3 을 더한 압력


class Fixed(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.values = values

    def forward(self, txy):
        return self.values


errors, _ = field_errors(Fixed(wrong), inputs, targets)
print(
    f"   무늬를 뒤집은 압력의 상대 오차 p {errors['p']:.2f}  ← 상수는 봐주지만 모양은 봐주지 않는다"
)

import math

import torch
from utils import PECLET, PINN, REYNOLDS, navier_stokes_2d

torch.manual_seed(0)


def taylor_green(txy, flip_p=False, scale_v=1.0, shift_c=0.0):
    """방정식을 정확히 만족하는 것으로 알려진 유동(테일러-그린 와류) + 그 위에 실린 농도."""
    t, x, y = txy.unbind(dim=1)
    decay = torch.exp(-2 * t / REYNOLDS)  # 소용돌이가 점성 때문에 서서히 약해진다
    u = torch.cos(x) * torch.sin(y) * decay
    v = -torch.sin(x) * torch.cos(y) * decay * scale_v
    p = -0.25 * (torch.cos(2 * x) + torch.cos(2 * y)) * decay**2
    c = 0.5 + 0.3 * torch.cos(x + shift_c) * torch.cos(y) * torch.exp(-2 * t / PECLET)
    return torch.stack([c, u, v, -p if flip_p else p], dim=1)


def rms(e):
    return e.pow(2).mean().sqrt().item()


names = ["e1 농도 수송", "e2 x 운동량", "e3 y 운동량", "e4 연속"]

print(f"1) 상수: PECLET = {PECLET}, REYNOLDS = {REYNOLDS}")
print()

print("2) 정답을 아는 유동을 넣으면 잔차 네 개가 모두 0 에 가깝다")
txy = torch.rand(2000, 3, dtype=torch.float64) * torch.tensor([10.0, 2 * math.pi, 2 * math.pi])
txy.requires_grad_(True)
outputs = taylor_green(txy)
residuals = navier_stokes_2d(outputs, txy)
print(
    f"   txy {tuple(txy.shape)}, outputs {tuple(outputs.shape)} → 잔차 4개, 각각 {tuple(residuals[0].shape)}  ← 점마다 숫자 하나"
)
for name, e in zip(names, residuals):
    print(f"   {name}: 잔차의 RMS {rms(e):.1e}")
print(f"   (비교: u 값의 RMS {rms(outputs[:, 1]):.2f})")
print()

print("3) 일부러 틀리게 만들면 해당하는 식의 잔차가 커진다")
cases = [
    ("그대로", {}),
    ("v 를 1.2배", {"scale_v": 1.2}),
    ("p 의 부호 반대", {"flip_p": True}),
    ("c 무늬를 x 로 0.5 이동", {"shift_c": 0.5}),
]
print(f"   {'e1':>8s} {'e2':>8s} {'e3':>8s} {'e4':>8s}   바꾼 것")
for label, kwargs in cases:
    e = navier_stokes_2d(taylor_green(txy, **kwargs), txy)
    print("   " + " ".join(f"{rms(r):8.1e}" for r in e) + f"   {label}")
print(
    "   → v 가 틀리면 v 가 든 식 네 개가 모두, p 가 틀리면 p 가 든 e2·e3 만, c 가 틀리면 c 가 든 e1 만 커진다"
)
print()

print("4) 학습하지 않은 PINN 의 출력을 넣으면")
model = PINN()
pts = (
    torch.rand(500, 3) * torch.tensor([14.0, 4.0, 4.0]) + torch.tensor([0.5, 1.5, -2.0])
).requires_grad_(True)
residuals = navier_stokes_2d(model(pts), pts)
for name, e in zip(names, residuals):
    print(f"   {name}: {tuple(e.shape)}  RMS {rms(e):.1e}  grad_fn={type(e.grad_fn).__name__}")
print("   → 잔차에 grad_fn 이 붙어 있다. 이 값을 줄이는 방향으로 가중치를 고칠 수 있다는 뜻이다")
print(
    "   → 잔차가 이미 작다. 출력이 거의 0 으로 평평해서다. '아무것도 흐르지 않는 상태'도 방정식은 만족한다"
)

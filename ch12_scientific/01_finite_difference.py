"""12.1 유한차분법 (Finite Difference Method)

라플라시안을 5점 차분 스텐실로 근사하면 "고정된 3×3 커널의 합성곱"이 된다.
이 점을 이용해 nn.Conv2d 와 같은 연산(F.conv2d)으로 앨런-칸(Allen-Cahn) 방정식
    u_t = Δu + (u - u³) / ε²
을 시간 전진(양함수 오일러)으로 푼다. 학습은 없고, 파이토치를 수치 계산 도구로 쓰는 예제다.
먼저 스텐실이 해석적인 라플라시안과 맞는지(2차 정확도) 확인한 뒤 시뮬레이션한다.

실행: uv run python ch12_scientific/01_finite_difference.py
"""

# %%
import itertools
import math

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from ptintro import get_device, save_fig, set_seed

set_seed(0)
device = get_device()
print(f"장치: {device}")


# %%
# 5점 스텐실 라플라시안: (u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4u[i,j]) / h²
# 가장자리는 값을 복제해 채운다(replicate padding) → 경계에서 기울기가 0인 노이만 경계 조건.
class Laplacian(nn.Module):
    def __init__(self, h):
        super().__init__()
        kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        # 학습하지 않는 상수 커널은 buffer 로 등록하면 .to(device) 때 함께 옮겨진다.
        self.register_buffer("kernel", kernel.view(1, 1, 3, 3) / h**2)

    def forward(self, u):  # u: (배치, 1, ny, nx)
        return F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), self.kernel)


def cell_centers(n, dtype=torch.float32):
    """[0, 1] 을 n 칸으로 나눈 격자의 칸 중심 좌표."""
    h = 1.0 / n
    return torch.linspace(0.5 * h, 1 - 0.5 * h, n, dtype=dtype)


# %%
# 스텐실 검증: u = cos(2πx)cos(2πy) 는 경계에서 기울기가 0이고, Δu = -8π²u 로 해석해를 안다.
# 격자 간격 h 를 절반으로 줄일 때마다 오차가 1/4 이 되면 2차 정확도다.
# h² 으로 나누는 계산이라 float32 는 반올림 오차가 먼저 드러난다. 검증만 float64(CPU)로 한다.
resolutions = [16, 32, 64, 128, 256]
max_errors = []
for n in resolutions:
    xs = cell_centers(n, torch.float64)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    u = torch.cos(2 * math.pi * xx) * torch.cos(2 * math.pi * yy)
    exact = -8 * math.pi**2 * u
    approx = Laplacian(1.0 / n).double()(u.view(1, 1, n, n)).view(n, n)
    max_errors.append((approx - exact).abs().max().item())

print("\n스텐실 검증 (해석해 Δu = -8π²u 와의 최대 오차)")
for i, (n, err) in enumerate(zip(resolutions, max_errors)):
    order = "" if i == 0 else f"  수렴 차수 ≈ {math.log2(max_errors[i - 1] / err):.2f}"
    print(f"  n = {n:3d}  오차 = {err:.3e}{order}")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
extent = [0, 1, 0, 1]
for ax, field, title in zip(axes, (exact, approx), ("analytic Laplacian", "5-point stencil")):
    im = ax.imshow(field.numpy(), origin="lower", extent=extent, cmap="jet")
    ax.set_title(f"{title} (n={resolutions[-1]})")
    fig.colorbar(im, ax=ax)
hs = [1.0 / n for n in resolutions]
axes[2].loglog(hs, max_errors, "o-", label="max error")
axes[2].loglog(hs, [max_errors[0] * (h / hs[0]) ** 2 for h in hs], "k--", label="slope 2")
axes[2].set_xlabel("grid spacing h")
axes[2].set_title("convergence")
axes[2].legend()
save_fig("ch12", "fdm_laplacian_check")


# %%
# 앨런-칸 방정식의 한 시간 스텝: u ← u + dt·[(u - u³)/ε² + Δu]
class AllenCahnStep(nn.Module):
    def __init__(self, h, dt, eps):
        super().__init__()
        self.laplacian = Laplacian(h)
        self.dt = dt
        self.eps = eps

    def forward(self, u):
        return u + self.dt * ((u - u**3) / self.eps**2 + self.laplacian(u))


def free_energy(u, h, eps):
    """E(u) = ∫ |∇u|²/2 + (u² - 1)²/(4ε²). 앨런-칸 방정식은 이 에너지를 줄이는 방향으로 흐른다."""
    dx = (u[..., :, 1:] - u[..., :, :-1]) / h
    dy = (u[..., 1:, :] - u[..., :-1, :]) / h
    gradient = 0.5 * (dx.pow(2).sum() + dy.pow(2).sum()) * h**2
    potential = ((u**2 - 1) ** 2 / (4 * eps**2)).sum() * h**2
    return (gradient + potential).item()


# %%
# 설정은 교재와 같다: 100×100 격자, dt = 0.1h² (양함수 오일러의 안정 조건 dt ≤ h²/4 안쪽),
# ε 은 두 상(u=±1) 사이 경계면이 격자 10칸 정도에 걸치도록 잡은 값.
n = 100
h = 1.0 / n
dt = 0.1 * h**2
eps = 10 * h / (2 * math.sqrt(2) * math.atanh(0.9))
n_steps = 301
print(f"\nh = {h}, dt = {dt:.1e}, eps = {eps:.4f}, 최종 시각 = {dt * (n_steps - 1):.4f}")

# 초기 조건: [-0.5, 0.5] 의 균일 난수
u = (torch.rand(1, 1, n, n) - 0.5).to(device)
step = AllenCahnStep(h, dt, eps).to(device)

snapshot_steps = [0, 100, 200, 300]
snapshots, energies = {}, []
with torch.no_grad():  # 미분이 필요 없는 순수 수치 계산
    for i in range(n_steps):
        if i in snapshot_steps:
            snapshots[i] = u.view(n, n).cpu()
        energies.append(free_energy(u, h, eps))
        u = step(u)

print(f"에너지: 처음 {energies[0]:.2f} → 마지막 {energies[-1]:.2f}")
monotone = all(e1 <= e0 for e0, e1 in itertools.pairwise(energies))
print(f"에너지가 매 스텝 줄어드는가: {monotone}")
print(f"u 범위: [{u.min().item():.3f}, {u.max().item():.3f}] (두 상 ±1 로 분리된다)")

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, i in zip(axes, snapshot_steps):
    im = ax.imshow(snapshots[i].numpy(), origin="lower", extent=extent, cmap="jet", vmin=-1, vmax=1)
    ax.set_title(f"t = {dt * i:.4f}")
    ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.8)
save_fig("ch12", "fdm_allen_cahn")

plt.figure(figsize=(6, 3.8))
plt.semilogy([i * dt for i in range(n_steps)], energies)
plt.xlabel("time")
plt.ylabel("free energy")
plt.title("Allen-Cahn: energy decreases monotonically")
save_fig("ch12", "fdm_allen_cahn_energy")

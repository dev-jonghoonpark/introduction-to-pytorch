"""5.2 활성화 함수

sigmoid, tanh, ReLU, LeakyReLU, ELU, GELU, SiLU의 함수 모양과 기울기(도함수)를 그려 저장한다.
기울기는 수식을 따로 쓰지 않고 autograd로 구한다. 마지막에 softmax가 점수(logits)를
확률 분포로 바꾸는 과정을 작은 예로 확인한다. (교재에는 노트북이 없어 새로 만든 예제다.)

실행: uv run python ch05_mlp/03_activations.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn

from ptintro import save_fig

# %%
# 비교할 활성화 함수. nn 모듈 형태로 쓰면 모델의 층으로 바로 넣을 수 있다.
activations = {
    "Sigmoid": nn.Sigmoid(),
    "Tanh": nn.Tanh(),
    "ReLU": nn.ReLU(),
    "LeakyReLU(0.1)": nn.LeakyReLU(0.1),
    "ELU": nn.ELU(),
    "GELU": nn.GELU(),
    "SiLU (Swish)": nn.SiLU(),
}

# %%
# 함수값과 기울기 계산.
# y.sum()을 역전파하면 각 원소가 서로 독립이므로 x.grad에 원소별 도함수 dy/dx가 담긴다.
xs = torch.linspace(-5, 5, 501)
curves = {}
for name, fn in activations.items():
    x = xs.clone().requires_grad_(True)
    y = fn(x)
    y.sum().backward()
    curves[name] = (y.detach(), x.grad)
xs_np = xs.numpy()  # matplotlib에는 넘파이 배열로 넘긴다

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (name, (y, grad)) in zip(axes.flat, curves.items()):
    ax.plot(xs_np, y.numpy(), label="f(x)")
    ax.plot(xs_np, grad.numpy(), "--", label="f'(x)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_ylim(-1.5, 2.5)
    ax.set_title(name)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
axes.flat[-1].axis("off")  # 7개라 마지막 칸은 비운다
save_fig("ch05", "03_activations")

# %%
# 기울기 소실 관점에서 본 차이: 기울기의 최댓값과 입력이 큰 곳(x=5), 음수인 곳(x=-5)의 기울기
print(f"{'함수':<16}{'최대 기울기':>10}{'x=5 기울기':>12}{'x=-5 기울기':>13}")
for name, (_, grad) in curves.items():
    print(f"{name:<16}{grad.max().item():>14.4f}{grad[-1].item():>14.4f}{grad[0].item():>14.4f}")
# sigmoid는 기울기가 최대 0.25라 층을 거칠 때마다 기울기가 1/4 이하로 줄고,
# tanh도 양 끝에서 0으로 포화한다. ReLU 계열은 양수 구간에서 기울기가 1로 유지된다.

# %%
# sigmoid를 n번 겹쳤을 때 입력에 대한 기울기가 얼마나 줄어드는지 직접 확인한다.
for name, fn in [("Sigmoid", torch.sigmoid), ("ReLU", torch.relu)]:
    x = torch.tensor(1.0, requires_grad=True)
    h = x
    for _ in range(10):
        h = fn(h)
    h.backward()
    print(f"{name}를 10번 겹친 함수의 x=1에서의 기울기: {x.grad.item():.2e}")

# %%
# softmax: 분류 모델의 출력 점수(logits)를 합이 1인 확률 분포로 바꾼다.
logits = torch.tensor([2.0, 1.0, 0.1])
probs = torch.softmax(logits, dim=0)
manual = torch.exp(logits) / torch.exp(logits).sum()  # 정의대로 직접 계산
print(f"logits       : {logits.tolist()}")
print(f"softmax      : {[round(p, 4) for p in probs.tolist()]} (합 {probs.sum().item():.4f})")
print(f"직접 계산    : {[round(p, 4) for p in manual.tolist()]}")

# 배치 입력에서는 dim으로 클래스 축을 지정한다. (배치 2개, 클래스 3개)
batch_logits = torch.tensor([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])
print(f"배치 softmax :\n{torch.softmax(batch_logits, dim=1)}")

# 모든 logit에 같은 값을 더해도 결과는 같고, logit을 키우면 분포가 뾰족해진다.
print(f"logits + 100 : {[round(p, 4) for p in torch.softmax(logits + 100, dim=0).tolist()]}")
print(f"logits * 5   : {[round(p, 4) for p in torch.softmax(logits * 5, dim=0).tolist()]}")

# %%
# 온도(temperature)에 따른 softmax 분포 변화
temperatures = [0.5, 1.0, 2.0, 5.0]
fig, axes = plt.subplots(1, len(temperatures), figsize=(12, 3), sharey=True)
for ax, t in zip(axes, temperatures):
    ax.bar(range(len(logits)), torch.softmax(logits / t, dim=0).numpy())
    ax.set_title(f"softmax(logits / {t})")
    ax.set_xticks(range(len(logits)))
    ax.set_xlabel("class")
axes[0].set_ylabel("probability")
save_fig("ch05", "03_softmax_temperature")

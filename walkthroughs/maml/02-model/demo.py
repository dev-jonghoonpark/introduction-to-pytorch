import copy
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from maml import X_RANGE, K, Regressor, sample_points, sample_task

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

print("1) 모델: 숫자 하나(x)를 받아 숫자 하나(y)를 낸다")
model = Regressor()
a, b = sample_task()
x_s, y_s = sample_points(a, b, K)
print(f"   입력 {tuple(x_s.shape)} → 출력 {tuple(model(x_s).shape)}")
for name, p in model.named_parameters():
    print(f"   {name:<13} {tuple(p.shape)!s:<9} {p.numel():5,d}개")
print(f"   {'합계':<11} {'':<9} {sum(p.numel() for p in model.parameters()):5,d}개")
print()


def train_on_support(model, x_s, y_s, steps, lr=0.01):
    """보통 방식: 모델을 복사해 서포트 점 5개로 SGD를 steps 번 한다."""
    net = copy.deepcopy(model)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.mse_loss(net(x_s), y_s)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net


print(f"2) 보통 방식: 무작위 초깃값에서 점 {K}개로 경사하강 (SGD, 학습률 0.01)")
print(f"   과제: a = {a.item():.2f}, b = {b.item():.2f}")
x_all, y_all = sample_points(a, b, 100)  # 같은 과제의 다른 점 100개. 함수 전체를 맞췄는지 잰다
print("   걸음   점 5개의 MSE   새 점 100개의 MSE")
for steps in (0, 1, 5, 10):
    net = train_on_support(model, x_s, y_s, steps)
    with torch.no_grad():
        print(
            f"   {steps:4d}   {F.mse_loss(net(x_s), y_s).item():10.3f}   {F.mse_loss(net(x_all), y_all).item():14.3f}"
        )
print()

print("3) 과제 200개로 평균을 내도 마찬가지다")
steps_list = (0, 1, 5, 10)
errors = torch.zeros(len(steps_list))
for _ in range(200):
    ta, tb = sample_task()
    xs, ys = sample_points(ta, tb, K)
    xq, yq = sample_points(ta, tb, 100)
    for i, steps in enumerate(steps_list):
        net = train_on_support(model, xs, ys, steps)
        with torch.no_grad():
            errors[i] += F.mse_loss(net(xq), yq).item() / 200
print("   걸음              " + "".join(f"{s:8d}" for s in steps_list))
print("   새 점 100개의 MSE " + "".join(f"{e:8.3f}" for e in errors.tolist()))
print("   → 10걸음을 가도 오차가 줄지 않는다")
print()

print("4) 그러면 오래 학습하면 되나? 같은 점 5개로 2,000걸음")
print("   걸음   점 5개의 MSE   새 점 100개의 MSE")
nets = {}
for steps in (10, 100, 2000):
    nets[steps] = train_on_support(model, x_s, y_s, steps)
    with torch.no_grad():
        print(
            f"   {steps:4d}   {F.mse_loss(nets[steps](x_s), y_s).item():10.3f}   {F.mse_loss(nets[steps](x_all), y_all).item():14.3f}"
        )
print("   → 점 5개는 거의 정확히 지나가지만, 점이 없는 곳의 오차는 그대로 남는다")

grid = torch.linspace(-X_RANGE, X_RANGE, 200).view(-1, 1)
plt.figure(figsize=(8, 4))
plt.plot(grid, a * torch.sin(grid + b), "r--", label="ground truth")
plt.plot(x_s, y_s, "g^", markersize=9, label=f"support points (K={K})")
with torch.no_grad():
    plt.plot(grid, model(grid), ":", color="tab:blue", label="random init (0 steps)")
    plt.plot(grid, nets[10](grid), "-.", color="tab:blue", label="10 SGD steps")
    plt.plot(grid, nets[2000](grid), "-", color="tab:blue", label="2000 SGD steps")
plt.title("Ordinary training from a random init, 5 points only")
plt.legend(fontsize=8)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(image_dir / "ordinary.png", dpi=100, bbox_inches="tight")
print("[[image:ordinary]]")
print(
    "   → 점 5개만으로는 '이것이 사인 함수'라는 것을 알 수 없다. 그 지식을 초깃값에 미리 넣어 두려는 것이 MAML이다"
)

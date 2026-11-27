import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from maml import X_RANGE, K, sample_points, sample_task

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

print("1) 과제 하나 = (진폭 a, 위상 b) 한 쌍: sample_task()")
tasks = [sample_task() for _ in range(5)]
for i, (a, b) in enumerate(tasks):
    print(
        f"   과제 {i}: a = {a.item():.3f}, b = {b.item():.3f}   →  y = {a.item():.3f}·sin(x + {b.item():.3f})"
    )
many = [sample_task() for _ in range(10000)]
a_all = torch.cat([a for a, _ in many])
b_all = torch.cat([b for _, b in many])
print(
    f"   10,000개를 뽑아 보면 a 는 {a_all.min():.2f} ~ {a_all.max():.2f}, b 는 {b_all.min():.2f} ~ {b_all.max():.2f} (π = 3.14)"
)
print()

print(f"2) 과제에서 점 {K}개 받기: sample_points(a, b, K)")
a, b = tasks[0]
x, y = sample_points(a, b, K)
print(
    f"   x: {tuple(x.shape)}, y: {tuple(y.shape)}   ← (점 개수, 1). nn.Linear(1, ...) 에 바로 넣을 수 있는 모양"
)
print("        x         y      a·sin(x + b)")
for xi, yi in zip(x.flatten(), y.flatten()):
    print(f"   {xi.item():7.3f}   {yi.item():7.3f}   {(a * torch.sin(xi + b)).item():7.3f}")
print(
    f"   x 는 -{X_RANGE:.0f} ~ {X_RANGE:.0f} 에서 무작위로 뽑는다. 모델이 받는 것은 이 x, y 뿐이다. a 와 b 는 알려 주지 않는다"
)
print()

print("3) 같은 과제에서 한 번 더 부르면 다른 점이 나온다")
x2, _ = sample_points(a, b, K)
print("   첫 번째 x:", "  ".join(f"{v:6.2f}" for v in x.flatten().tolist()))
print("   두 번째 x:", "  ".join(f"{v:6.2f}" for v in x2.flatten().tolist()))
print("   → 6단계에서 첫 묶음을 '서포트', 두 번째 묶음을 '쿼리'로 쓴다")
print()

print(f"4) 과제 5개와 과제마다 받는 점 {K}개")
grid = torch.linspace(-X_RANGE, X_RANGE, 200)
plt.figure(figsize=(8, 4))
for i, (a, b) in enumerate(tasks):
    x, y = sample_points(a, b, K)
    plt.plot(
        grid,
        a * torch.sin(grid + b),
        color=f"C{i}",
        alpha=0.6,
        label=f"a={a.item():.1f}, b={b.item():.1f}",
    )
    plt.plot(x, y, "o", color=f"C{i}")
plt.title(f"5 tasks: y = a sin(x + b), {K} points each")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(image_dir / "tasks.png", dpi=100, bbox_inches="tight")
print("[[image:tasks]]")
print("   → 곡선은 정답이고, 모델에게 주어지는 것은 같은 색 점 5개뿐이다")

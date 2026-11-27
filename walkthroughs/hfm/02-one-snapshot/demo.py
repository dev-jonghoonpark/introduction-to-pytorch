import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from mat_to_numpy import load_mat, snapshot

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)

fields = load_mat()
times = fields["T"][0]

print("1) snapshot(fields, index): 한 시각의 모든 점을 텐서 두 개로")
inputs, targets = snapshot(fields, 0)
print(f"   inputs  : {tuple(inputs.shape)}  {inputs.dtype}  ← 열 순서 (t, x, y)")
print(f"   targets : {tuple(targets.shape)}  {targets.dtype}  ← 열 순서 (c, u, v, p)")
print(f"   inputs[:3]  =\n{inputs[:3]}")
print(f"   targets[:3] =\n{targets[:3]}")
print(
    f"   t 열에 든 값의 종류: {[round(t, 2) for t in inputs[:, 0].unique().tolist()]}  ← 한 시각이므로 한 가지뿐"
)
print()

print("2) index = -1 은 마지막 시각")
inputs, targets = snapshot(fields, -1)
print(f"   t = {inputs[0, 0].item():.2f}  (시각 목록의 마지막 값 {times[-1]:.2f})")
print()

print("3) 마지막 시각에서 물리량마다 평균과 표준편차")
for i, name in enumerate("cuvp"):
    col = targets[:, i]
    print(
        f"   {name}: 평균 {col.mean().item():7.3f}  표준편차 {col.std().item():.3f}  "
        f"범위 [{col.min().item():7.3f}, {col.max().item():6.3f}]"
    )
print("   → u 는 평균이 0.7 근처다. 유체가 대체로 +x 방향(왼쪽에서 오른쪽)으로 흐른다는 뜻이다")
print()

print("4) 마지막 시각의 네 물리량을 그림으로 (4개 중 1개 점만)")
keep = torch.arange(0, len(inputs), 4)
x, y = inputs[keep, 1].numpy(), inputs[keep, 2].numpy()
titles = ["c  (observed)", "u  (hidden)", "v  (hidden)", "p  (hidden)"]
fig, axes = plt.subplots(2, 2, figsize=(8, 6.4))
for ax, i, title in zip(axes.flat, range(4), titles):
    sc = ax.scatter(x, y, c=targets[keep, i].numpy(), cmap="jet", s=1)
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, shrink=0.8)
fig.suptitle(f"t = {times[-1]:.2f}")
fig.tight_layout()
fig.savefig(image_dir / "fields.png", dpi=100, bbox_inches="tight")
plt.close(fig)
print("[[image:fields]]")
print("   → 학습에 쓰는 것은 왼쪽 위(c) 하나다. 나머지 셋은 채점할 때만 꺼낸다")
print()

print("5) 농도 c 가 시간에 따라 변하는 모습 (시각 11개 중 4개)")
picks = [0, 3, 7, 10]
fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
for ax, j in zip(axes, picks):
    inp, tgt = snapshot(fields, j)
    ax.scatter(
        inp[keep, 1].numpy(),
        inp[keep, 2].numpy(),
        c=tgt[keep, 0].numpy(),
        cmap="jet",
        s=1,
        vmin=0.5,
        vmax=1.0,
    )
    ax.set_title(f"c at t = {times[j]:.2f}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(image_dir / "c_over_time.png", dpi=100, bbox_inches="tight")
plt.close(fig)
print("[[image:c_over_time]]")
print("   → 농도 무늬가 흐름을 타고 움직인다. 이 움직임 속에 속도에 대한 단서가 들어 있다")

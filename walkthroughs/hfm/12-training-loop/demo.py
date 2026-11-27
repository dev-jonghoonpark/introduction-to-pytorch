import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import train as train_module
from mat_to_numpy import load_data
from train import build_model, plot_history, train

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


# plot_history 는 outputs/ch12/ 에 저장한다. demo 에서는 저장 위치만 바꿔 끼운다
train_module.save_fig = save_fig_here

torch.manual_seed(0)
device = torch.device("cpu")
txy_data, c_data, txy_eqns, fields = load_data()
print()
model = build_model(txy_data, device)

ITERATIONS, BATCH = 30, 500
print(
    f"1) train(): {ITERATIONS}회, 배치 {BATCH}  (완성본 기본값은 300회, 배치 2,000. demo 는 1분 안에 끝나도록 줄였다)"
)
history = train(model, txy_data, c_data, txy_eqns, iterations=ITERATIONS, batch_size=BATCH, lr=1e-3)
print()

print("2) 돌려받은 기록")
print(f"   history 의 키 {list(history)}, 길이 {len(history['data'])}  ← 스텝마다 하나씩")


def avg(values):
    return sum(values) / len(values)


for key, label in (("data", "데이터 손실"), ("eqns", "방정식 손실")):
    print(
        f"   {label}: 처음 5회 평균 {avg(history[key][:5]):.3e} → 마지막 5회 평균 {avg(history[key][-5:]):.3e}"
    )
print()

print("3) plot_history(): 두 손실을 로그 눈금으로")
plot_history(history)
print(
    "   → 세로축이 로그 눈금이다. 두 손실의 크기가 100배 넘게 달라서 보통 눈금으로는 한쪽이 바닥에 붙는다"
)

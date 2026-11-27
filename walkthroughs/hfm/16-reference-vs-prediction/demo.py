import os
from pathlib import Path

import evaluation
import matplotlib.pyplot as plt
import torch
from evaluation import load_model, plot_snapshot
from mat_to_numpy import load_mat, snapshot
from utils import field_errors

from ptintro import ROOT

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
tag = ""


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    plt.savefig(image_dir / f"{name}{tag}.png", dpi=60, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}{tag}]]")


evaluation.save_fig = save_fig_here

# 15단계와 같은 가중치: 완성본 train.py 를 기본 설정(300회, 배치 2,000)으로 돌려 저장한 파일
WEIGHTS = Path(__file__).resolve().parents[1] / "hfm_300.pth"
torch.manual_seed(0)
model = load_model(WEIGHTS, torch.device("cpu"))
fields = load_mat()
print(f"가중치: {WEIGHTS.relative_to(ROOT)}  (기본 설정 300회 학습)")
print()

print("1) plot_snapshot(model, fields, index=-1): 마지막 시각의 정답과 예측")
plot_snapshot(model, fields, index=-1)
print(
    "   → 물리량마다 왼쪽이 정답(reference), 오른쪽이 예측(prediction)이다. 두 그림은 같은 색 눈금을 쓴다"
)
print()

print("2) 그림 속 숫자: 마지막 시각에서 예측이 얼마나 넓게 퍼져 있나")
inputs, targets = snapshot(fields, -1)
errors, pred = field_errors(model, inputs, targets)
print("        상대 오차 |  정답 범위            |  예측 범위")
for i, name in enumerate("cuvp"):
    print(
        f"   {name}:   {errors[name]:6.3f}  | [{targets[:, i].min().item():6.3f}, {targets[:, i].max().item():6.3f}]   | [{pred[:, i].min().item():6.3f}, {pred[:, i].max().item():6.3f}]"
    )
print("   → 예측 범위가 정답 범위보다 훨씬 좁은 물리량은 그림에서 한 가지 색으로 보인다")
print()

print("3) 다른 시각도 그릴 수 있다: index=0 (첫 시각)")
tag = "_first"
plot_snapshot(model, fields, index=0)

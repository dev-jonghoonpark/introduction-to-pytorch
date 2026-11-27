import os
from pathlib import Path

import evaluation
import matplotlib.pyplot as plt
import torch
from evaluation import FIELD_NAMES, errors_over_time, load_model, plot_error_graph
from mat_to_numpy import load_mat

from ptintro import ROOT

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=80, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


evaluation.save_fig = save_fig_here

# 미리 학습해 둔 가중치. 완성본 train.py 를 기본 설정(300회, 배치 2,000)으로 돌려 저장한 파일이다.
# demo 안에서 300회를 돌리면 몇 분이 걸리므로, 따로 돌린 결과를 시리즈 폴더에 넣어 두고 불러온다.
WEIGHTS = Path(__file__).resolve().parents[1] / "hfm_300.pth"
device = torch.device("cpu")

print("1) load_model: 파일이 없으면 무엇을 하라고 알려 주고 끝낸다")
try:
    load_model("no_such_file.pth", device)
except SystemExit as e:
    print("   SystemExit: " + str(e).replace("\n", "\n               "))
print()

print(
    f"2) load_model: {WEIGHTS.relative_to(ROOT)}  ({WEIGHTS.stat().st_size / 1e6:.2f}MB, 기본 설정 300회 학습)"
)
model = load_model(WEIGHTS, device)
print(f"   model.training = {model.training}  ← eval 모드로 돌려준다")
print(
    f"   model.mean = {[round(v, 3) for v in model.mean.tolist()]}  ← 학습 데이터를 읽지 않았는데 정규화 통계가 들어 있다"
)
print(f"   model.std  = {[round(v, 3) for v in model.std.tolist()]}")
print()

print("3) errors_over_time: 시각 11개 전부에서 채점")
fields = load_mat()
history = errors_over_time(model, fields)
print(f"   돌려받은 기록: 키 {list(history)}, 물리량마다 값 {len(history[FIELD_NAMES[0]])}개")
print()

print("4) plot_error_graph: 시각별 오차를 물리량마다")
plot_error_graph(fields["T"][0], history)
print(
    "   → 가로축은 시각이다. 점이 11개인 것은 스냅숏이 11개라서다. 간격이 고르지 않은 것도 보인다"
)

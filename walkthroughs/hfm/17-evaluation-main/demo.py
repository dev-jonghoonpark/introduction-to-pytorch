import contextlib
import io
import os
import sys
from pathlib import Path

import evaluation
import matplotlib.pyplot as plt
import torch
from mat_to_numpy import load_mat, snapshot
from utils import MODEL_PATH, PINN, field_errors

from ptintro import ROOT

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    dpi = 60 if "prediction" in name else 80
    plt.savefig(image_dir / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


evaluation.save_fig = save_fig_here

# 미리 학습해 둔 가중치. 완성본 train.py 를 따로 돌려서 시리즈 폴더에 넣어 둔 기록이다.
#   hfm_300.pth   : uv run python ch12_scientific/hfm/train.py                      (기본 설정 300회)
#   hfm_3000.pth  : uv run python ch12_scientific/hfm/train.py --iterations 3000    (있을 때만 쓴다)
SERIES = Path(__file__).resolve().parents[1]
W300, W3000, LOG3000 = SERIES / "hfm_300.pth", SERIES / "hfm_3000.pth", SERIES / "hfm_3000.log"

print("1) 인자의 기본값")
sys.argv = ["evaluation.py"]
args = evaluation.parse_args()
print(f"   --datapath  {Path(args.datapath).relative_to(ROOT)}")
print(
    f"   --modelpath {Path(args.modelpath).relative_to(ROOT)}  ← train.py 가 저장하는 곳과 같은가: {Path(args.modelpath) == MODEL_PATH}"
)
print()

torch.manual_seed(0)
print(
    f"2) main() 실행: uv run python evaluation.py --modelpath {W300.relative_to(ROOT)}   (기본 설정 300회 학습)"
)
sys.argv = ["evaluation.py", "--modelpath", str(W300)]
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    evaluation.main()
print("-" * 72)
print(buffer.getvalue().replace(str(ROOT) + "/", ""), end="")
print("-" * 72)
print()

print("3) 학습량에 따른 마지막 시각(t = 14.88)의 상대 오차")
fields = load_mat()
inputs, targets = snapshot(fields, -1)
torch.manual_seed(0)
trained = evaluation.load_model(W300, torch.device("cpu"))
torch.manual_seed(0)
untrained = PINN(
    mean=trained.mean, std=trained.std
)  # 같은 정규화 통계, 같은 시드로 만든 학습 전 모델
rows = [("학습 전", untrained)]
for label, path in (("300회", W300), ("3,000회", W3000)):
    if not path.exists():
        continue
    rows.append((label, evaluation.load_model(path, torch.device("cpu"))))
print("          c       u       v       p   |  예측한 u 의 범위    예측한 p 의 범위   | 학습량")
for label, model in rows:
    errors, pred = field_errors(model, inputs, targets)
    print(
        "   "
        + "".join(f"{errors[name]:8.3f}" for name in "cuvp")
        + f"   | [{pred[:, 1].min().item():6.3f}, {pred[:, 1].max().item():6.3f}]"
        + f"   [{pred[:, 3].min().item():6.3f}, {pred[:, 3].max().item():6.3f}]   | {label}"
    )
print(
    f"   {' ' * 32}   | [{targets[:, 1].min().item():6.3f}, {targets[:, 1].max().item():6.3f}]"
    f"   [{targets[:, 3].min().item():6.3f}, {targets[:, 3].max().item():6.3f}]   | 정답"
)
print("   (0 이면 완벽, 1 이면 평균만 맞힌 수준)")
print()

print("4) 더 길게 돌린 기록 (3,000회)")
if W3000.exists() and LOG3000.exists():
    print("   demo 에서 돌린 것이 아니다. 따로 돌린 실행의 출력을 그대로 옮겼다")
    print("-" * 72)
    print(LOG3000.read_text().replace(str(ROOT) + "/", ""), end="")
    print("-" * 72)
else:
    print(
        "   없다. 3,000회 학습을 따로 돌렸지만 이 페이지를 만들 때까지 끝나지 않아 결과를 싣지 못했다"
    )
    print("   → 300회보다 길게 돌렸을 때 u, v, p 가 복원되는지는 이 페이지에서 확인하지 못했다")

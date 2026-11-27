import contextlib
import io
import os
import sys
from pathlib import Path

# ptintro 가 import 될 때 이 값을 읽으므로 import 보다 먼저 켠다.
os.environ["QUICK"] = "1"

import matplotlib.pyplot as plt
import train
from utils import MODEL_PATH

from ptintro import ROOT

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
saved = []


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    saved.append(f"{name}_{len(saved) + 1}")
    plt.savefig(image_dir / f"{saved[-1]}.png", dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[[image:{saved[-1]}]]")


train.save_fig = save_fig_here


def run_main(*argv):
    """명령줄에서 실행한 것처럼 main() 을 부른다. 출력의 절대 경로는 저장소 기준 경로로 줄여서 보여 준다."""
    sys.argv = ["train.py", *argv]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        train.main()
    print("-" * 72)
    print(buffer.getvalue().replace(str(ROOT) + "/", ""), end="")
    print("-" * 72)


# demo 는 저장소의 models/hfm.pth 를 덮어쓰지 않도록 다른 경로에 저장한다
demo_path = ROOT / ".claude" / "hfm" / "demo_train.pth"
demo_path.parent.mkdir(parents=True, exist_ok=True)
demo_path.unlink(missing_ok=True)
shown = demo_path.relative_to(ROOT)

print("1) 인자의 기본값 (이 demo 는 QUICK=1 로 돌린다)")
sys.argv = ["train.py"]
args = train.parse_args()
print(f"   --datapath    {Path(args.datapath).relative_to(ROOT)}")
print(
    f"   --modelpath   {Path(args.modelpath).relative_to(ROOT)}  ← utils.MODEL_PATH 와 같은가: {Path(args.modelpath) == MODEL_PATH}"
)
print(f"   --num_samples {args.num_samples:,}   --lr {args.lr}   --resume {args.resume}")
print(
    f"   --batch_size  {args.batch_size}   --iterations {args.iterations}  ← QUICK=1 일 때의 값. 평소에는 2,000 과 300 이다"
)
print()

print(f"2) main() 실행: QUICK=1 uv run python train.py --modelpath {shown}")
run_main("--modelpath", str(demo_path))
print(f"   저장된 파일: {shown}  {demo_path.stat().st_size / 1e6:.2f}MB")
print()

print("3) --resume: 저장한 가중치에서 3회 더")
run_main("--modelpath", str(demo_path), "--resume", "--iterations", "3")
print(
    "   → 이번 '학습 전 상대 오차'가 2번의 '학습 후 상대 오차'와 같다. 저장한 곳에서 이어서 학습한 것이다"
)
demo_path.unlink()

"""단계의 demo.py를 실행하고 출력(output.txt)과 그림(images/)을 그 단계 폴더에 저장한다.

    uv run python tools/run_step.py gan 03     # gan 시리즈의 3단계만
    uv run python tools/run_step.py gan all    # gan 시리즈 전부

demo.py는 그 단계 폴더를 작업 디렉터리로 해서 실행되므로 `from gan import ...` 처럼
같은 폴더의 코드를 바로 import 할 수 있다. 그림은 환경 변수 IMAGE_DIR 아래에 PNG로 저장하고,
출력에 `[[image:이름]]` 한 줄을 찍으면 사이트에서 그 자리에 그림이 들어간다.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(step_dir: Path) -> None:
    images = step_dir / "images"
    shutil.rmtree(images, ignore_errors=True)
    env = dict(
        os.environ,
        IMAGE_DIR=str(images),
        MPLBACKEND="Agg",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    print(f"run {step_dir.parent.name}/{step_dir.name} ...", end=" ", flush=True)
    start = time.time()
    proc = subprocess.run(
        [sys.executable, "demo.py"],
        check=False,
        cwd=step_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.exit(f"실패\n{proc.stdout}\n{proc.stderr}")
    (step_dir / "output.txt").write_text(proc.stdout)
    print(f"{time.time() - start:.1f}초")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    series, arg = sys.argv[1], sys.argv[2]
    # 단계 폴더는 "NN-이름" 꼴이다. full_run 처럼 미리 돌린 결과를 두는 폴더는 건너뛴다
    steps = sorted(
        p
        for p in (ROOT / "walkthroughs" / series).iterdir()
        if p.is_dir() and p.name[:2].isdigit() and p.name[2:3] == "-"
    )
    for s in steps:
        if arg == "all" or s.name.startswith(arg.zfill(2)):
            run(s)

"""예제 스크립트가 함께 쓰는 공통 도구.

- 장치 선택: ``get_device()``
- 재현성: ``set_seed()``
- 경로: ``DATA_DIR``, ``OUTPUT_DIR``, ``MODEL_DIR``
- 빠른 점검 모드: 환경 변수 ``QUICK=1`` 이면 ``epochs()`` 와 ``subset()`` 이 작은 값으로 줄여 준다
- 그림 저장: ``save_fig()``
"""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

QUICK = os.environ.get("QUICK", "0") not in ("", "0", "false", "False")


def _mps_usable() -> bool:
    """MPS를 실제로 써도 되는지 확인한다.

    torch 2.15의 MPS 백엔드는 macOS 15에 추가된 Metal API를 호출한다.
    macOS 14에서는 ``is_available()`` 이 True여도 nn.Linear 같은 기본 연산에서
    프로세스가 그대로 죽으므로(SIGABRT) macOS 15 미만에서는 쓰지 않는다.
    """
    if not torch.backends.mps.is_available():
        return False
    major = int((platform.mac_ver()[0] or "0").split(".")[0])
    return major >= 15


def get_device() -> torch.device:
    """CUDA, Apple Silicon(MPS), CPU 순으로 쓸 수 있는 장치를 고른다.

    환경 변수 ``PTINTRO_DEVICE`` (예: ``cpu``)로 강제로 지정할 수 있다.
    """
    forced = os.environ.get("PTINTRO_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _mps_usable():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epochs(full: int, quick: int = 1) -> int:
    """평소에는 ``full``, QUICK 모드에서는 ``quick`` 을 돌려준다."""
    return quick if QUICK else full


def subset(dataset: Dataset, n: int = 512) -> Dataset:
    """QUICK 모드에서만 데이터 세트를 앞에서 ``n`` 개로 줄인다."""
    if QUICK and len(dataset) > n:
        return Subset(dataset, range(n))
    return dataset


def output_dir(chapter: str) -> Path:
    path = OUTPUT_DIR / chapter
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_fig(chapter: str, name: str) -> Path:
    """현재 matplotlib 그림을 ``outputs/<chapter>/<name>.png`` 로 저장하고 닫는다."""
    import matplotlib.pyplot as plt

    path = output_dir(chapter) / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"그림 저장: {path.relative_to(ROOT)}")
    return path

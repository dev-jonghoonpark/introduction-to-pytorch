"""9.4.1 의사 라벨링(Pseudo Labeling)

라벨이 있는 데이터는 조금, 없는 데이터는 많을 때 모델의 예측을 라벨처럼 써서 함께 학습하는
준지도 학습이다. MNIST 60,000장 중 200장만 학습용 라벨이 있다고 가정하고 다음 세 가지를 비교한다.
  0) 기준 모델: 라벨이 있는 200장만으로 학습
  1) 방법 1: 학습 중인 모델의 예측을 그때그때 의사 라벨로 써서 손실에 더한다
  2) 방법 2: 기준 모델로 확신도가 높은 예측만 골라 의사 라벨 데이터를 만든 뒤 이어서 학습한다

이 파일은 import 해도 학습이 시작되지 않는다. 실행은 맨 아래 main() 에서만 한다.

실행: uv run python ch09_improvement/09_pseudo_labeling.py
"""

# %%
import torch

# %%
# ── 데이터: 라벨 학습 200 / 검증 1,000 / 라벨 없음 58,800 / 평가 10,000 ──────


def to_tensor(images: torch.Tensor) -> torch.Tensor:
    """(N, 28, 28) uint8 → (N, 1, 28, 28) float [0, 1]"""
    return images.unsqueeze(1).float() / 255


def balanced_split(labels: torch.Tensor, n_per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
    """클래스마다 ``n_per_class`` 개씩 무작위로 뽑은 인덱스와 나머지 인덱스를 돌려준다."""
    picked = []
    for cls in labels.unique():
        idx = (labels == cls).nonzero().flatten()
        picked.append(idx[torch.randperm(len(idx))[:n_per_class]])
    picked = torch.cat(picked)
    rest_mask = torch.ones(len(labels), dtype=torch.bool)
    rest_mask[picked] = False
    return picked, rest_mask.nonzero().flatten()

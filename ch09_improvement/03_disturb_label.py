"""9.1.6 교란 라벨(DisturbLabel)

학습할 때마다 배치 안의 라벨 일부를 일부러 틀린(무작위) 라벨로 바꿔서, 모델이 학습 데이터의
라벨을 그대로 외우지 못하게 하는 기법이다. 입력이 아니라 "손실 계산에 쓰는 라벨"에 잡음을 넣는다.
CIFAR-10에서 작은 CNN을 그대로 학습한 경우와 교란 라벨을 쓴 경우를 비교한다.

실행: uv run python ch09_improvement/03_disturb_label.py
"""

# %%
import torch
from _common import cifar10_loaders, fit, make_cnn
from torch import nn

from ptintro import epochs, get_device, set_seed

device = get_device()
EPOCHS = epochs(12)  # 교재는 50 에폭
ALPHA = 0.3  # 교란 비율. 교재는 30(%)으로 썼다. 논문 권장값은 10~20%
print(f"장치: {device}")


# %%
class DisturbLabel(nn.Module):
    """라벨마다 확률 ``alpha`` 로 "K개 클래스 중 하나를 균등하게 다시 뽑은 값"으로 바꾼다.

    다시 뽑은 값이 원래 정답일 수도 있으므로, 라벨 하나가 따르는 분포는
      정답 클래스: 1 - alpha·(K-1)/K,  나머지 클래스: 각각 alpha/K
    이다. 교재는 이 분포를 직접 만든 뒤 OneHotCategorical 로 표본을 뽑았고,
    여기서는 같은 분포를 마스크와 randint 로 장치(GPU/MPS) 위에서 바로 만든다.
    """

    def __init__(self, alpha: float, num_classes: int) -> None:
        super().__init__()
        self.alpha = alpha
        self.num_classes = num_classes

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        disturb = torch.rand(y.shape, device=y.device) < self.alpha
        random_labels = torch.randint_like(y, self.num_classes)
        return torch.where(disturb, random_labels, y)


# %%
# 실제로 얼마나 바뀌는지 확인: 기대 비율은 alpha·(K-1)/K
set_seed(0)
disturb_labels = DisturbLabel(alpha=ALPHA, num_classes=10)
labels = torch.randint(0, 10, (100_000,))
changed = (disturb_labels(labels) != labels).float().mean().item()
print(f"라벨이 실제로 바뀐 비율: {changed:.4f} (기대값 {ALPHA * 9 / 10:.4f})")
print(f"원본 라벨 : {labels[:16].tolist()}")
print(f"교란 라벨 : {disturb_labels(labels[:16]).tolist()}")

# %%
train_loader, _, test_loader = cifar10_loaders(
    train_n=5_000, test_n=5_000
)  # CPU에서도 몇 분에 끝나게 일부만
criterion = nn.CrossEntropyLoss()

results = {}
for name, label_fn in [("기본", None), (f"교란 라벨(α={ALPHA})", disturb_labels)]:
    print(f"\n[{name}]")
    set_seed(0)  # 두 모델의 초기 가중치와 배치 순서를 같게 한다
    model = make_cnn().to(device)  # 교재는 ResNet-18 (_common.py의 make_cnn 설명 참고)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # 핵심: 학습 루프에서 손실을 계산하기 직전에 labels = disturb_labels(labels) 를 한 줄 넣는다.
    # 평가할 때는 라벨을 건드리지 않는다.
    results[name] = fit(
        model, train_loader, test_loader, criterion, optimizer, device, EPOCHS, label_fn=label_fn
    )

# %%
# 교란 라벨의 학습 손실은 틀린 라벨까지 포함해서 잰 값이라 기본 모델보다 높은 것이 정상이다.
# 정규화는 학습을 느리게 만들기도 한다. 에폭이 짧아 과적합이 심하지 않은 구간에서는
# 교란 라벨 쪽 정확도가 오히려 낮게 나올 수 있다(ALPHA를 0.1로 낮추거나 에폭을 늘려 비교해 볼 것).
print("\n결과 (마지막 에폭)")
for name, history in results.items():
    print(
        f"  {name:<14} 학습 손실 {history['train_loss'][-1]:.3f} | "
        f"평가 손실 {history['test_loss'][-1]:.3f} | 평가 정확도 {history['test_acc'][-1]:.2f}%"
    )

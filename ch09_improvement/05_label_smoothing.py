"""9.1.8 라벨 스무딩(Label Smoothing)

정답 클래스에 1, 나머지에 0을 주는 원-핫 라벨 대신 정답의 확률을 조금 덜어 나머지 클래스에
나눠 주는 기법이다. 교재처럼 손실 함수를 직접 구현한 뒤, 지금은
`nn.CrossEntropyLoss(label_smoothing=...)` 한 줄로 된다는 것을 값 비교로 확인한다.
이어서 CIFAR-10에서 일반 교차 엔트로피와 라벨 스무딩으로 학습한 작은 CNN을 비교한다.

실행: uv run python ch09_improvement/05_label_smoothing.py
"""

# %%
import torch
from _common import cifar10_loaders, evaluate, fit, make_cnn
from torch import nn

from ptintro import epochs, get_device, set_seed

device = get_device()
EPOCHS = epochs(12)  # 교재는 50 에폭
SMOOTHING = 0.2
print(f"장치: {device}")


# %%
# ── 직접 구현 ─────────────────────────────────────────────────────────────────
class LabelSmoothingLoss(nn.Module):
    """라벨 스무딩 교차 엔트로피.

    덜어 낸 확률 ``smoothing`` 을 어떻게 나누느냐에 따라 두 가지 정의가 있다.
    - ``uniform_over_all=True`` (원 논문, PyTorch): K개 클래스 전체에 ε/K 씩 나눈다.
      정답 1-ε+ε/K, 나머지 ε/K
    - ``uniform_over_all=False`` (교재): 정답을 뺀 K-1개에 ε/(K-1) 씩 나눈다.
      정답 1-ε, 나머지 ε/(K-1)
    """

    def __init__(self, num_classes: int, smoothing: float = 0.0, uniform_over_all: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.uniform_over_all = uniform_over_all

    def smooth(self, target: torch.Tensor) -> torch.Tensor:
        """정수 라벨 (N,) → 부드러운 라벨 분포 (N, K)."""
        one_hot = nn.functional.one_hot(target, self.num_classes).float()
        if self.uniform_over_all:
            return one_hot * (1 - self.smoothing) + self.smoothing / self.num_classes
        off_value = self.smoothing / (self.num_classes - 1)
        return one_hot * (1 - self.smoothing) + (1 - one_hot) * off_value

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = pred.log_softmax(dim=-1)
        return (-self.smooth(target) * log_prob).sum(dim=-1).mean()


# %%
# ── 내장 구현과 값 비교 ───────────────────────────────────────────────────────
set_seed(0)
K = 10
logits = torch.randn(6, K)
targets = torch.randint(0, K, (6,))

manual = LabelSmoothingLoss(K, SMOOTHING)
textbook = LabelSmoothingLoss(K, SMOOTHING, uniform_over_all=False)
builtin = nn.CrossEntropyLoss(label_smoothing=SMOOTHING)

torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
print(f"\n정답이 {targets[0].item()}번 클래스일 때의 라벨 분포 (ε={SMOOTHING})")
print(f"  ε/K 방식(PyTorch)   : {manual.smooth(targets[:1])[0]}")
print(f"  ε/(K-1) 방식(교재)  : {textbook.smooth(targets[:1])[0]}")

loss_manual = manual(logits, targets)
loss_builtin = builtin(logits, targets)
print(f"\n직접 구현(ε/K)                     : {loss_manual.item():.6f}")
print(f"nn.CrossEntropyLoss(label_smoothing) : {loss_builtin.item():.6f}")
print(f"  두 값이 일치한다: {torch.allclose(loss_manual, loss_builtin)}")

# 교재 방식(ε/(K-1))은 내장 구현에 ε' = ε·K/(K-1) 을 넣은 것과 같다.
loss_textbook = textbook(logits, targets)
loss_converted = nn.CrossEntropyLoss(label_smoothing=SMOOTHING * K / (K - 1))(logits, targets)
print(f"교재 구현(ε/(K-1))                   : {loss_textbook.item():.6f}")
print(f"내장 구현에 ε·K/(K-1)={SMOOTHING * K / (K - 1):.4f} 을 준 값 : {loss_converted.item():.6f}")
print(f"  두 값이 일치한다: {torch.allclose(loss_textbook, loss_converted)}")

# 부드러운 라벨 분포를 직접 만들어 확률 타깃으로 넘겨도 같은 값이 나온다.
loss_soft = nn.CrossEntropyLoss()(logits, manual.smooth(targets))
print(f"확률 타깃을 직접 넘긴 값             : {loss_soft.item():.6f}")
assert torch.allclose(loss_manual, loss_builtin) and torch.allclose(loss_textbook, loss_converted)


# %%
# ── CIFAR-10 학습 비교 ────────────────────────────────────────────────────────
@torch.inference_mode()
def mean_confidence(model: nn.Module, loader) -> float:
    """모델이 고른 클래스에 준 확률의 평균. 과신할수록 1에 가깝다."""
    model.eval()
    confidences = [model(x.to(device)).softmax(dim=1).max(dim=1).values.cpu() for x, _ in loader]
    return torch.cat(confidences).mean().item()


train_loader, _, test_loader = cifar10_loaders(
    train_n=5_000, test_n=5_000
)  # CPU에서도 몇 분에 끝나게 일부만
results = {}
for name, criterion in [
    ("교차 엔트로피", nn.CrossEntropyLoss()),
    (f"라벨 스무딩(ε={SMOOTHING})", nn.CrossEntropyLoss(label_smoothing=SMOOTHING)),
]:
    print(f"\n[{name}]")
    set_seed(0)  # 두 모델의 초기 가중치와 배치 순서를 같게 한다
    model = make_cnn().to(device)  # 교재는 ResNet-18 (_common.py의 make_cnn 설명 참고)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    fit(model, train_loader, test_loader, criterion, optimizer, device, EPOCHS)
    test_loss, test_acc = evaluate(model, test_loader, device)
    results[name] = (test_loss, test_acc, mean_confidence(model, test_loader))

# 평가 손실은 두 모델 모두 일반 교차 엔트로피로 잰 값이다.
print("\n결과 (평가 데이터)")
for name, (loss, acc, conf) in results.items():
    print(f"  {name:<16} 정확도 {acc:.2f}% | 교차 엔트로피 {loss:.3f} | 평균 확신도 {conf:.3f}")
print("  평균 확신도가 정확도(를 0~1로 본 값)보다 높으면 과신, 낮으면 확신이 부족한 것이다.")

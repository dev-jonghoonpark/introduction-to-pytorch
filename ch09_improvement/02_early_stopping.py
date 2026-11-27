"""9.1.2 조기 종료(Early Stopping)

검증 손실이 더 이상 줄지 않으면 학습을 멈추고, 검증 손실이 가장 낮았던 시점의 가중치로 되돌린다.
CIFAR-10 일부로 작은 CNN을 학습하면 몇 에폭 만에 과적합이 시작되는데,
EarlyStopping 클래스가 그 지점을 잡아 최적 가중치를 저장/복원하는 과정을 보여준다.

실행: uv run python ch09_improvement/02_early_stopping.py
"""

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from _common import cifar10_loaders, evaluate, make_cnn, train_one_epoch
from torch import nn

from ptintro import MODEL_DIR, epochs, get_device, save_fig, set_seed

set_seed(0)
device = get_device()
MAX_EPOCHS = epochs(
    30, quick=3
)  # 최대 에폭. 조기 종료가 그 전에 멈춘다 (교재는 51 에폭을 끝까지 학습)
PATIENCE = 4
PATH = MODEL_DIR / "cifar_resnet_early.pth"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
print(f"장치: {device}")


# %%
class EarlyStopping:
    """검증 손실이 ``patience`` 에폭 연속으로 나아지지 않으면 멈추라고 알려준다.

    손실이 나아질 때마다 그때의 가중치(state_dict)를 ``path`` 에 저장해 둔다.
    """

    def __init__(self, path: Path, patience: int = 5, min_delta: float = 0.0) -> None:
        self.path = path
        self.patience = patience
        self.min_delta = min_delta  # 이 값보다 적게 줄어든 것은 개선으로 치지 않는다
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.counter = 0  # 개선 없이 지나간 에폭 수

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """에폭이 끝날 때마다 부른다. 학습을 멈춰야 하면 True."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch, self.counter = val_loss, epoch, 0
            torch.save(model.state_dict(), self.path)
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        """저장해 둔 최적 가중치를 모델에 다시 넣는다."""
        model.load_state_dict(torch.load(self.path, weights_only=True))


# %%
# 학습 10,000장 / 검증 5,000장. 검증 데이터는 학습에 쓰지 않고 멈출 시점을 정하는 데만 쓴다.
# 평가(test) 데이터로 멈출 시점을 정하면 평가 결과가 낙관적으로 나온다.
train_loader, val_loader, test_loader = cifar10_loaders(train_n=10_000, val_n=5_000)

model = make_cnn().to(device)  # 교재는 ResNet-18 (_common.py의 make_cnn 설명 참고)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
early_stopping = EarlyStopping(PATH, patience=PATIENCE)

# %%
train_losses, val_losses = [], []
for epoch in range(1, MAX_EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, device)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    stop = early_stopping.step(val_loss, model, epoch)
    mark = (
        "← 최저, 가중치 저장"
        if early_stopping.counter == 0
        else f"(개선 없음 {early_stopping.counter}/{PATIENCE})"
    )
    print(
        f"[{epoch:2d}] 학습 손실 {train_loss:.3f} | 검증 손실 {val_loss:.3f} | 검증 정확도 {val_acc:.2f}% {mark}"
    )
    if stop:
        print(f"검증 손실이 {PATIENCE} 에폭 연속 개선되지 않아 {epoch} 에폭에서 멈춘다.")
        break

# %%
# 마지막 가중치(과적합이 진행된 상태)와 되돌린 최적 가중치를 평가 데이터로 비교한다.
last_loss, last_acc = evaluate(model, test_loader, device)
early_stopping.restore(model)
best_loss, best_acc = evaluate(model, test_loader, device)

print(
    f"\n마지막 에폭({len(val_losses)}) 가중치 : 평가 손실 {last_loss:.3f} | 평가 정확도 {last_acc:.2f}%"
)
print(
    f"최적 에폭({early_stopping.best_epoch}) 가중치   : "
    f"평가 손실 {best_loss:.3f} | 평가 정확도 {best_acc:.2f}%"
)

# %%
x = range(1, len(train_losses) + 1)
plt.figure(figsize=(6, 4))
plt.plot(x, train_losses, label="train")
plt.plot(x, val_losses, label="validation")
plt.axvline(early_stopping.best_epoch, color="gray", linestyle="--", label="best (restored)")
plt.title("Loss")
plt.xlabel("epoch")
plt.legend()
save_fig("ch09", "02_early_stopping")

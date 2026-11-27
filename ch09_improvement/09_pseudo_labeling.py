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
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from ptintro import (
    DATA_DIR,
    MODEL_DIR,
    QUICK,
    epochs,
    get_device,
    set_seed,
)

EPOCHS = epochs(60, quick=10)  # 교재는 501 에폭. 라벨 데이터가 200장이라 한 에폭이 2배치뿐이다
ALPHA_MAX = 1.0  # 의사 라벨 손실의 최대 가중치 (교재는 1e-4 라서 사실상 영향이 없다)
T1, T2 = int(EPOCHS * 0.2), int(EPOCHS * 0.7)  # 가중치를 올리기 시작하는/최댓값에 닿는 에폭
THRESHOLD = 0.99  # 방법 2에서 의사 라벨로 채택할 최소 확신도
# 교재는 학습 라벨을 클래스마다 100장(총 1,000장) 썼다. 그 설정에서는 기준 모델이 이미 96%를 넘어
# 의사 라벨의 효과가 잘 보이지 않아서 20장(총 200장)으로 줄였다.
TRAIN_PER_CLASS = 20  # 클래스마다 라벨이 있는 학습 데이터 수
VAL_PER_CLASS = 100  # 클래스마다 검증 데이터 수 (교재와 같다. 실전에서는 이만큼의 라벨도 귀하다)


# %%
# ── 데이터: 라벨 학습 200 / 검증 1,000 / 라벨 없음 58,800 / 평가 10,000 ──────
@dataclass
class SemiData:
    """준지도 학습에 쓰는 데이터 묶음. 이미지는 (N, 1, 28, 28) float, 라벨은 (N,) long."""

    x_train: torch.Tensor  # 라벨이 있는 학습 데이터
    y_train: torch.Tensor
    x_val: torch.Tensor  # 가장 좋은 가중치를 고르는 데 쓰는 검증 데이터
    y_val: torch.Tensor
    x_unlabeled: torch.Tensor  # 라벨이 없다고 가정한 데이터
    y_unlabeled_true: torch.Tensor  # 그 실제 정답. 학습에는 쓰지 않고 의사 라벨 채점에만 쓴다
    x_test: torch.Tensor
    y_test: torch.Tensor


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


def load_data() -> SemiData:
    """MNIST를 읽어 라벨 학습 200 / 검증 1,000 / 라벨 없음 58,800 / 평가 10,000으로 나눈다."""
    mnist_train = datasets.MNIST(DATA_DIR, train=True, download=True)
    mnist_test = datasets.MNIST(DATA_DIR, train=False, download=True)
    images, targets = to_tensor(mnist_train.data), mnist_train.targets
    x_test, y_test = to_tensor(mnist_test.data), mnist_test.targets

    # 클래스마다 (학습 20 + 검증 100)장만 라벨이 있다고 하고, 그것을 다시 학습/검증으로 나눈다.
    labeled_idx, unlabeled_idx = balanced_split(targets, TRAIN_PER_CLASS + VAL_PER_CLASS)
    x_labeled, y_labeled = images[labeled_idx], targets[labeled_idx]
    train_idx, val_idx = balanced_split(y_labeled, TRAIN_PER_CLASS)
    x_unlabeled, y_unlabeled_true = images[unlabeled_idx], targets[unlabeled_idx]

    if QUICK:  # 빠른 점검에서는 라벨 없는 데이터와 평가 데이터를 줄인다
        x_unlabeled, y_unlabeled_true = x_unlabeled[:5000], y_unlabeled_true[:5000]
        x_test, y_test = x_test[:2000], y_test[:2000]

    return SemiData(
        x_train=x_labeled[train_idx],
        y_train=y_labeled[train_idx],
        x_val=x_labeled[val_idx],
        y_val=y_labeled[val_idx],
        x_unlabeled=x_unlabeled,
        y_unlabeled_true=y_unlabeled_true,
        x_test=x_test,
        y_test=y_test,
    )


def make_loader(*tensors: torch.Tensor, batch_size: int) -> DataLoader:
    """텐서 묶음을 섞어서 배치로 내주는 데이터 로더."""
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)


# %%
# ── 모델과 평가 ───────────────────────────────────────────────────────────────
class Net(nn.Module):
    """교재와 같은 CNN. 합성곱 2층 + FC 3층, 입력 (N, 1, 28, 28) → 출력 (N, 10)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3),  # 28x28 → 26x26
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # → 13x13
            nn.Conv2d(64, 192, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # → 6x6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(192 * 6 * 6, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@torch.inference_mode()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
    """전체 데이터에 대한 클래스별 확률 (N, 10)을 CPU 텐서로 돌려준다."""
    device = next(model.parameters()).device
    model.eval()
    probs = [
        model(x[i : i + batch_size].to(device)).softmax(dim=1).cpu()
        for i in range(0, len(x), batch_size)
    ]
    return torch.cat(probs)


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """정확도(%)."""
    return (predict(model, x).argmax(dim=1) == y).float().mean().item() * 100


# %%
# ── 학습 ──────────────────────────────────────────────────────────────────────
def alpha_schedule(epoch: int) -> float:
    """의사 라벨 손실의 가중치. 초반(T1까지)에는 0, 이후 T2까지 선형으로 ALPHA_MAX까지 올린다.

    학습 초반의 모델은 예측이 부정확해서, 처음부터 의사 라벨을 믿으면 틀린 라벨을 학습하게 된다.
    """
    if epoch < T1:
        return 0.0
    if epoch < T2:
        return ALPHA_MAX * (epoch - T1) / (T2 - T1)
    return ALPHA_MAX


def pseudo_loss(model: nn.Module, extra: list[torch.Tensor], online: bool) -> torch.Tensor:
    """라벨 없는 배치 하나에 대한 의사 라벨 손실.

    online=True  : extra = [이미지]. 지금 모델의 예측(argmax)을 의사 라벨로 쓴다(방법 1).
    online=False : extra = [이미지, 미리 만들어 둔 의사 라벨](방법 2).
    """
    device = next(model.parameters()).device
    outputs = model(extra[0].to(device))
    # 의사 라벨은 정답처럼 쓰는 값이므로 기울기가 흐르지 않게 detach 한다.
    pseudo = outputs.detach().argmax(dim=1) if online else extra[1].to(device)
    return nn.functional.cross_entropy(outputs, pseudo)


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    extra_loader: DataLoader | None = None,
    alpha: float = 0.0,
    online: bool = True,
) -> None:
    """한 에폭 학습한다. 손실 = 라벨 데이터 손실 + alpha · 의사 라벨 손실.

    alpha 가 0이거나 extra_loader 가 없으면 라벨 데이터만으로 학습한다.
    """
    device = next(model.parameters()).device
    model.train()
    use_extra = extra_loader is not None and alpha > 0
    # zip은 짧은 쪽(라벨 데이터 2배치)에 맞춰 끝난다. 라벨 없는 데이터는 에폭마다 다른 일부가 쓰인다.
    batches = zip(train_loader, extra_loader) if use_extra else ((b, None) for b in train_loader)
    for (inputs, labels), extra in batches:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(inputs), labels)
        if extra is not None:
            loss = loss + alpha * pseudo_loss(model, extra, online)
        loss.backward()
        optimizer.step()


def fit(
    model: nn.Module,
    data: SemiData,
    path: Path,
    extra_loader: DataLoader | None = None,
    online: bool = True,
) -> float:
    """EPOCHS 만큼 학습하고, 검증 정확도가 가장 높았던 가중치로 잰 평가 정확도(%)를 돌려준다."""
    train_loader = make_loader(data.x_train, data.y_train, batch_size=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_acc = 0.0

    for epoch in range(EPOCHS):
        alpha = alpha_schedule(epoch) if extra_loader is not None else 0.0
        train_one_epoch(model, optimizer, train_loader, extra_loader, alpha, online)

        val_acc = accuracy(model, data.x_val, data.y_val)
        if val_acc >= best_acc:  # 검증 정확도가 가장 높은 시점의 가중치를 남긴다
            best_acc = val_acc
            torch.save(model.state_dict(), path)
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(
                f"  [{epoch:3d}] α={alpha:.2f} | 검증 정확도 {val_acc:.2f}% (최고 {best_acc:.2f}%)"
            )

    model.load_state_dict(torch.load(path, weights_only=True))
    return accuracy(model, data.x_test, data.y_test)


# %%
# ── 세 가지 실험 ──────────────────────────────────────────────────────────────
def train_baseline(data: SemiData, device: torch.device) -> tuple[nn.Module, float]:
    """0) 기준 모델: 라벨이 있는 학습 데이터만으로 학습한다."""
    set_seed(0)
    model = Net().to(device)
    acc = fit(model, data, MODEL_DIR / "mnist_pseudo_baseline.pth")
    return model, acc


def train_online_pseudo(data: SemiData, device: torch.device) -> float:
    """1) 방법 1: 학습 중인 모델의 예측을 그때그때 의사 라벨로 쓴다."""
    set_seed(0)
    model = Net().to(device)
    unlabeled_loader = make_loader(data.x_unlabeled, batch_size=256)
    return fit(model, data, MODEL_DIR / "mnist_pseudo_online.pth", unlabeled_loader, online=True)


def select_pseudo_labels(
    model: nn.Module, x_unlabeled: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """모델의 예측 라벨 (N,)과, 확신도가 ``threshold`` 이상인지 나타내는 마스크 (N,)를 돌려준다."""
    confidence, pseudo_labels = predict(model, x_unlabeled).max(dim=1)
    return pseudo_labels, confidence >= threshold


def report_pseudo_labels(pseudo: torch.Tensor, selected: torch.Tensor, truth: torch.Tensor) -> None:
    """의사 라벨을 몇 장 채택했고 실제 정답과 얼마나 같은지 출력한다."""
    all_correct = (pseudo == truth).float().mean().item() * 100
    selected_correct = (pseudo[selected] == truth[selected]).float().mean().item() * 100
    print(f"  채택 {selected.sum().item():,} / {len(pseudo):,}장")
    print(
        f"  의사 라벨이 실제 정답과 같은 비율: 전체 {all_correct:.2f}% → 채택한 것만 {selected_correct:.2f}%"
    )


def train_offline_pseudo(baseline: nn.Module, data: SemiData, device: torch.device) -> float:
    """2) 방법 2: 기준 모델로 확신도 높은 의사 라벨 데이터를 만든 뒤 기준 모델에서 이어서 학습한다."""
    pseudo, selected = select_pseudo_labels(baseline, data.x_unlabeled, THRESHOLD)
    report_pseudo_labels(pseudo, selected, data.y_unlabeled_true)
    pseudo_loader = make_loader(data.x_unlabeled[selected], pseudo[selected], batch_size=256)

    set_seed(0)
    model = Net().to(device)
    model.load_state_dict(baseline.state_dict())
    return fit(model, data, MODEL_DIR / "mnist_pseudo_offline.pth", pseudo_loader, online=False)


# %%
def main() -> None:
    set_seed(0)
    device = get_device()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"장치: {device}")

    data = load_data()
    print(f"라벨 학습 {len(data.x_train):,} (클래스별 {torch.bincount(data.y_train).tolist()})")
    print(
        f"검증 {len(data.x_val):,} | 라벨 없음 {len(data.x_unlabeled):,} | 평가 {len(data.x_test):,}"
    )

    results = {}
    print("\n[기준 모델] 라벨 데이터만으로 학습")
    baseline, results["기준(라벨 데이터만)"] = train_baseline(data, device)

    print("\n[방법 1] 학습 중인 모델의 예측을 의사 라벨로 사용")
    results["방법 1(학습 중 의사 라벨)"] = train_online_pseudo(data, device)

    print(f"\n[방법 2] 기준 모델의 예측 중 확신도 {THRESHOLD} 이상만 의사 라벨로 채택")
    results["방법 2(확신도로 고른 의사 라벨)"] = train_offline_pseudo(baseline, data, device)

    print(f"\n평가 정확도 ({EPOCHS} 에폭, 검증 정확도가 가장 높았던 가중치 기준)")
    for name, acc in results.items():
        print(f"  {name:<22} {acc:.2f}%")


# %%
if __name__ == "__main__":
    main()

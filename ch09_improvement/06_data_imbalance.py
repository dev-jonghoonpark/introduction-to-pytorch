"""9.2 데이터 불균형

클래스마다 데이터 수가 크게 다를 때 쓰는 두 가지 방법과 결과를 읽는 도구를 다룬다.
- 9.2.1 가중 무작위 샘플링: WeightedRandomSampler 로 소수 클래스를 더 자주 뽑는다
- 9.2.2 가중 손실 함수: CrossEntropyLoss(weight=...) 로 소수 클래스의 손실을 더 크게 본다
- 9.2.3 혼동 행렬: 어떤 클래스를 어떤 클래스로 틀렸는지 본다
sklearn 내장 손글씨 숫자(8x8)에서 5~9번 클래스를 10장씩만 남겨 불균형을 만들고 세 모델을 비교한다.

실행: uv run python ch09_improvement/06_data_imbalance.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ptintro import epochs, save_fig, set_seed

set_seed(0)
EPOCHS = epochs(30, quick=10)  # 데이터가 1,000장도 안 돼서 CPU로 몇 초면 끝난다
NUM_CLASSES = 10
MINORITY_N = 10  # 소수 클래스(5~9)에 남길 학습 데이터 수

# %%
# ── 불균형 데이터 만들기 ──────────────────────────────────────────────────────
# 교재는 직접 준비한 이미지 폴더(ImageFolder)를 썼다. 여기서는 내려받을 필요가 없는 sklearn 데이터를 쓴다.
# 평가 데이터는 균형을 그대로 둬서 소수 클래스의 성능이 잘 드러나게 한다.
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)  # 픽셀 값 0~16 → 0~1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)

rng = np.random.default_rng(0)
keep = []
for cls in range(NUM_CLASSES):
    idx = np.where(y_train == cls)[0]
    keep.extend(idx if cls < 5 else rng.choice(idx, MINORITY_N, replace=False))
X_train, y_train = torch.from_numpy(X_train[keep]), torch.from_numpy(y_train[keep])
X_test, y_test = torch.from_numpy(X_test), torch.from_numpy(y_test)

train_set = TensorDataset(X_train, y_train)
class_counts = torch.bincount(y_train, minlength=NUM_CLASSES)
print(f"학습 데이터 클래스별 개수: {class_counts.tolist()}")
print(f"평가 데이터 클래스별 개수: {torch.bincount(y_test).tolist()}")

# %%
# ── 9.2.1 가중 무작위 샘플링 ──────────────────────────────────────────────────
# 샘플 하나하나에 "뽑힐 가중치"를 준다. 자기 클래스 개수의 역수를 주면
# 클래스별 가중치 합이 같아져서 모든 클래스가 같은 확률로 뽑힌다.
# 라벨로 바로 인덱싱하므로 데이터가 클래스 순서로 정렬돼 있지 않아도 된다.
sample_weights = 1.0 / class_counts[y_train]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

loader_rs = DataLoader(train_set, batch_size=32, shuffle=True)  # 일반 무작위 샘플링
loader_wrs = DataLoader(
    train_set, batch_size=32, sampler=sampler
)  # sampler와 shuffle은 함께 못 쓴다

print("\n[가중 무작위 샘플링] 첫 배치의 클래스별 개수")
print(f"  일반 샘플링: {torch.bincount(next(iter(loader_rs))[1], minlength=NUM_CLASSES).tolist()}")
print(f"  가중 샘플링: {torch.bincount(next(iter(loader_wrs))[1], minlength=NUM_CLASSES).tolist()}")
epoch_labels = torch.cat([labels for _, labels in loader_wrs])
print(f"  가중 샘플링 한 에폭 전체: {torch.bincount(epoch_labels, minlength=NUM_CLASSES).tolist()}")
# 복원 추출이므로 소수 클래스의 같은 샘플이 한 에폭에 여러 번 나온다(과적합에 주의).

# %%
# ── 9.2.2 가중 손실 함수 ──────────────────────────────────────────────────────
# 클래스별 가중치를 손실에 곱한다. 가중치를 정하는 방법은 여러 가지다.
weights_textbook = 1 - class_counts / class_counts.sum()  # 교재: 1 - (클래스 비율)
weights_balanced = class_counts.sum() / (NUM_CLASSES * class_counts)  # 개수의 역수에 비례
torch.set_printoptions(precision=3, sci_mode=False)
print("\n[가중 손실 함수] 클래스별 가중치")
print(f"  1 - 비율(교재)     : {weights_textbook}")
print(f"  개수의 역수에 비례 : {weights_balanced}")
# 교재 방식은 클래스가 많을수록 가중치가 모두 1 근처로 몰려 차이가 작다. 아래 학습에는 역수 방식을 쓴다.

# weight를 주면 평균을 낼 때 샘플 수가 아니라 "가중치의 합"으로 나눈다는 점을 확인한다.
logits, targets = torch.randn(6, NUM_CLASSES), torch.tensor([0, 1, 5, 5, 9, 2])
weighted = nn.CrossEntropyLoss(weight=weights_balanced)(logits, targets)
per_sample = nn.functional.cross_entropy(logits, targets, reduction="none")
w = weights_balanced[targets]
manual = (w * per_sample).sum() / w.sum()
print(f"  CrossEntropyLoss(weight) {weighted.item():.6f} == 직접 계산 {manual.item():.6f}")
assert torch.allclose(weighted, manual)


# %%
# ── 세 방법으로 학습해 비교 ───────────────────────────────────────────────────
def train(loader: DataLoader, criterion: nn.Module) -> np.ndarray:
    """작은 MLP를 학습하고 평가 데이터에 대한 예측 라벨을 돌려준다."""
    set_seed(0)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, NUM_CLASSES))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        model.train()
        for inputs, labels in loader:
            optimizer.zero_grad()
            criterion(model(inputs), labels).backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        return model(X_test).argmax(dim=1).numpy()


predictions = {
    "baseline": train(loader_rs, nn.CrossEntropyLoss()),
    "weighted sampling": train(loader_wrs, nn.CrossEntropyLoss()),
    "weighted loss": train(loader_rs, nn.CrossEntropyLoss(weight=weights_balanced)),
}

print(f"\n[결과] 평가 데이터, {EPOCHS} 에폭")
print(f"  {'방법':<18} {'정확도':>6} {'다수(0~4) 재현율':>14} {'소수(5~9) 재현율':>14}")
for name, pred in predictions.items():
    recall = recall_score(y_test, pred, average=None, zero_division=0)  # 클래스별 재현율
    accuracy = (pred == y_test.numpy()).mean()
    print(f"  {name:<18} {accuracy:>8.3f} {recall[:5].mean():>18.3f} {recall[5:].mean():>18.3f}")

# %%
# ── 9.2.3 혼동 행렬 ───────────────────────────────────────────────────────────
# 행이 실제 라벨, 열이 예측 라벨이다. 대각선이 맞힌 개수.
# 교재는 seaborn heatmap으로 그렸는데, sklearn의 ConfusionMatrixDisplay 만으로 충분하다.
actual = [1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
prediction = [1, 2, 2, 0, 2, 2, 1, 2, 0, 1, 0, 2, 2, 2, 2, 2]
print("\n[혼동 행렬] 교재의 작은 예 (행: 실제, 열: 예측)")
print(confusion_matrix(actual, prediction))

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (name, pred) in zip(axes, predictions.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name)
save_fig("ch09", "06_confusion_matrix")
# 기본 모델은 소수 클래스(5~9) 행의 값이 대각선을 벗어나 다수 클래스 열로 몰린다.

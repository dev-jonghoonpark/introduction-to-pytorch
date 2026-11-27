"""5.5 교차 검증

집값 예측 MLP를 K-겹 교차 검증(sklearn KFold)으로 평가한다.
학습 데이터를 K개로 나눠 매번 다른 한 조각을 검증용으로 쓰고, K개의 검증 RMSE 평균과
표준편차로 모델(하이퍼파라미터)의 성능을 가늠한다. 평가 데이터는 마지막에 한 번만 쓴다.

실행: uv run python ch05_mlp/06_cross_validation.py
"""

# %%
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from ptintro import DATA_DIR, epochs, get_device, set_seed

set_seed(42)
device = get_device()
print(f"장치: {device}")

# %%
# 데이터: 평가 데이터 30%를 먼저 떼어 두고, 나머지 70% 안에서 교차 검증을 한다.
df = pd.read_csv(DATA_DIR / "reg.csv", index_col=0)
X = torch.tensor(df.drop(columns="Price").to_numpy(), dtype=torch.float32)
Y = torch.tensor(df["Price"].to_numpy(), dtype=torch.float32).unsqueeze(1)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# 데이터가 작으므로 통째로 장치에 올려 둔다.
trainset = TensorDataset(X_train.to(device), Y_train.to(device))
testset = TensorDataset(X_test.to(device), Y_test.to(device))
print(f"학습 {len(trainset)}개, 평가 {len(testset)}개")


# %%
class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(13, 50), nn.ReLU(), nn.Linear(50, 30), nn.ReLU(), nn.Linear(30, 1)
        )

    def forward(self, x):
        return self.net(x)


criterion = nn.MSELoss()
num_epochs = epochs(200, quick=10)


def fit(dataset):
    """새 모델을 만들어 주어진 데이터로 학습한다. 겹마다 처음부터 다시 학습해야 한다."""
    model = Regressor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-7)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    for _ in range(num_epochs):
        model.train()
        for inputs, values in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), values)
            loss.backward()
            optimizer.step()
    return model


def evaluate(model, dataset):
    """데이터 세트 전체에 대한 RMSE"""
    model.eval()
    squared_error = 0.0
    with torch.no_grad():
        for inputs, values in DataLoader(dataset, batch_size=64):
            squared_error += ((model(inputs) - values) ** 2).sum().item()
    return (squared_error / len(dataset)) ** 0.5


# %%
# K-겹 교차 검증. KFold.split은 (학습 인덱스, 검증 인덱스)를 K번 돌려준다.
# Subset으로 인덱스에 해당하는 샘플만 골라 DataLoader에 넘긴다.
k = 5
kfold = KFold(n_splits=k, shuffle=True, random_state=42)

val_scores = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(np.arange(len(trainset))), start=1):
    train_fold = Subset(trainset, train_idx.tolist())
    val_fold = Subset(trainset, val_idx.tolist())

    model = fit(train_fold)
    train_rmse = evaluate(model, train_fold)
    val_rmse = evaluate(model, val_fold)
    val_scores.append(val_rmse)
    print(
        f"겹 {fold}/{k} (학습 {len(train_fold)}, 검증 {len(val_fold)}): "
        f"학습 RMSE {train_rmse:.4f}, 검증 RMSE {val_rmse:.4f}"
    )

print(f"교차 검증 점수: {np.mean(val_scores):.4f} ± {np.std(val_scores):.4f}")

# %%
# 교차 검증은 설정을 고르기 위한 절차다. 최종 모델은 학습 데이터 전체로 다시 학습하고
# 따로 떼어 둔 평가 데이터로 한 번만 평가한다.
final_model = fit(trainset)
print(f"최종 모델 학습 RMSE: {evaluate(final_model, trainset):.4f}")
print(f"최종 모델 평가 RMSE: {evaluate(final_model, testset):.4f}")

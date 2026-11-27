"""9.1.7 교란 값(DisturbValue)

회귀 문제에서 학습할 때마다 타깃값 일부에 작은 가우시안 잡음을 더해 과적합을 줄이는 기법이다.
`data/reg.csv`(특징 13개 → Price) 회귀에서 잡음을 넣지 않은 모델과 넣은 모델의
평가 RMSE를 여러 시드로 비교한다.

실행: uv run python ch09_improvement/04_disturb_value.py
"""

# %%
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptintro import DATA_DIR, epochs, set_seed

# 데이터가 506행뿐이고 모델도 작아서 CPU가 더 빠르다.
EPOCHS = epochs(400, quick=20)  # 교재와 같은 400 에폭
SEEDS = [0, 1, 2] if EPOCHS < 400 else [0, 1, 2, 3, 4]
ALPHA = 0.3  # 한 배치에서 잡음을 더할 타깃의 비율
NOISE_STD = 1e-2  # 잡음의 표준편차 (Price는 0~1로 정규화돼 있다)

# %%
df = pd.read_csv(DATA_DIR / "reg.csv", index_col=0)
X = torch.tensor(df.drop(columns="Price").to_numpy(), dtype=torch.float32)
Y = torch.tensor(df["Price"].to_numpy(), dtype=torch.float32).unsqueeze(1)
print(f"데이터: X {tuple(X.shape)}, Y {tuple(Y.shape)}")


# %%
def disturb_value(values: torch.Tensor, alpha: float, std: float) -> torch.Tensor:
    """타깃 중 비율 ``alpha`` 만큼만 골라 N(0, std²) 잡음을 더한다.

    교재 구현은 잡음을 지울 위치를 중복을 허용해 뽑아서 실제 비율이 alpha보다 커진다.
    여기서는 원소마다 확률 alpha로 독립적으로 고른다.
    """
    mask = torch.rand_like(values) < alpha
    return values + torch.randn_like(values) * std * mask


set_seed(0)
sample = torch.full((8, 1), 0.5)
print(f"교란 전: {sample.flatten().tolist()}")
print(
    f"교란 후: {[round(v, 4) for v in disturb_value(sample, ALPHA, NOISE_STD).flatten().tolist()]}"
)


# %%
class Regressor(nn.Module):
    """교재와 같은 MLP. 출력층의 ReLU만 뺐다(출력이 0에 갇혀 학습이 멈추는 경우를 피하려고)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(13, 50),
            nn.ReLU(),
            nn.Linear(50, 30),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(30, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.inference_mode()
def rmse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()  # 드롭아웃을 꺼야 온전한 모델로 평가된다
    return nn.functional.mse_loss(model(x), y).sqrt().item()


def run(seed: int, disturb: bool) -> tuple[float, float]:
    """한 번 학습하고 (학습 RMSE, 평가 RMSE)를 돌려준다."""
    set_seed(seed)
    # 교재가 기준으로 삼은 논문을 따라 학습:평가 = 50:50으로 나눈다.
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.5, random_state=seed)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)

    model = Regressor()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-7)

    for _ in range(EPOCHS):
        model.train()
        for inputs, values in loader:
            if disturb:
                values = disturb_value(values, ALPHA, NOISE_STD)  # 핵심: 타깃에만 잡음을 더한다
            optimizer.zero_grad()
            loss = criterion(model(inputs), values)
            loss.backward()
            optimizer.step()

    return rmse(model, x_train, y_train), rmse(model, x_test, y_test)


# %%
results: dict[str, list[tuple[float, float]]] = {"기본": [], "교란 값": []}
for seed in SEEDS:
    for name, disturb in [("기본", False), ("교란 값", True)]:
        results[name].append(run(seed, disturb))
    base, dv = results["기본"][-1], results["교란 값"][-1]
    print(f"seed {seed}: 기본 평가 RMSE {base[1]:.4f} | 교란 값 평가 RMSE {dv[1]:.4f}")

print(f"\n{len(SEEDS)}개 시드 평균 ± 표준편차 ({EPOCHS} 에폭)")
for name, values in results.items():
    train, test = np.array(values).T
    print(
        f"  {name:<5}: 학습 RMSE {train.mean():.4f} ± {train.std():.4f} | "
        f"평가 RMSE {test.mean():.4f} ± {test.std():.4f}"
    )
# 이 데이터에서는 두 방법의 차이가 시드에 따른 편차(표준편차)보다 작다.
# 데이터가 작으면 한 번의 실행 결과로 기법의 효과를 판단할 수 없다는 점도 함께 볼 것.

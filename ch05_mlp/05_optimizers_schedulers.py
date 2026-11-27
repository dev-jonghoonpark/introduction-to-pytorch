"""5.4 최적화 기법과 스케줄링

집값 예측 MLP를 같은 초기 가중치에서 출발시켜 SGD, Momentum, Nesterov, RMSprop, Adam, AdamW로
각각 학습하고 손실 곡선을 비교한다. 이어서 StepLR, ExponentialLR, CosineAnnealingLR,
OneCycleLR, 워밍업+코사인 스케줄러가 학습률을 어떻게 바꾸는지 그림으로 확인하고,
스케줄러를 학습 루프에 넣는 위치를 보여준다.

교재의 MADGRAD는 외부 패키지(`pip install madgrad`, `madgrad.MADGRAD(model.parameters())`)라
여기서는 설치하지 않고 torch.optim에 들어 있는 옵티마이저만 비교한다.

실행: uv run python ch05_mlp/05_optimizers_schedulers.py
"""

# %%
import copy

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

from ptintro import DATA_DIR, epochs, get_device, save_fig, set_seed

set_seed(42)
device = get_device()
print(f"장치: {device}")

# %%
# 데이터: 5.1.2와 같은 집값 데이터. 텐서가 이미 있으면 TensorDataset으로 바로 묶을 수 있다.
df = pd.read_csv(DATA_DIR / "reg.csv", index_col=0)
X = torch.tensor(df.drop(columns="Price").to_numpy(), dtype=torch.float32)
Y = torch.tensor(df["Price"].to_numpy(), dtype=torch.float32).unsqueeze(1)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.5, random_state=42)
X_train, X_test = X_train.to(device), X_test.to(device)
Y_train, Y_test = Y_train.to(device), Y_test.to(device)
trainset = TensorDataset(X_train, Y_train)


def make_model():
    return nn.Sequential(
        nn.Linear(13, 50), nn.ReLU(), nn.Linear(50, 30), nn.ReLU(), nn.Linear(30, 1)
    )


criterion = nn.MSELoss()


def rmse(model, x, y):
    model.eval()
    with torch.no_grad():
        return torch.sqrt(criterion(model(x), y)).item()


def train(model, optimizer, num_epochs, scheduler=None):
    """에폭마다 학습 손실(MSE)을 기록하며 학습한다. 스케줄러는 에폭 끝에서 한 번 호출한다."""
    # 옵티마이저끼리 같은 순서의 미니배치를 보도록 셔플 난수를 고정한다.
    loader = DataLoader(
        trainset, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0)
    )
    history = []
    for _ in range(num_epochs):
        model.train()
        running = 0.0
        for inputs, values in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), values)
            loss.backward()
            optimizer.step()
            running += loss.item()
        if scheduler is not None:
            scheduler.step()  # 반드시 optimizer.step() 뒤에 호출한다
        history.append(running / len(loader))
    return history


# %%
# --- 옵티마이저 비교 ---
# 모두 같은 초기 가중치에서 시작한다. 학습률은 각 기법에서 흔히 쓰는 값이다.
optimizer_factories = {
    "SGD": lambda p: torch.optim.SGD(p, lr=0.01),
    "SGD + Momentum": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9),
    "SGD + Nesterov": lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True),
    "RMSprop": lambda p: torch.optim.RMSprop(p, lr=0.001),
    "Adam": lambda p: torch.optim.Adam(p, lr=0.001),
    # AdamW는 가중치 감쇠를 기울기에 섞지 않고 가중치에 직접 적용한다(decoupled weight decay).
    "AdamW": lambda p: torch.optim.AdamW(p, lr=0.001, weight_decay=0.01),
}

num_epochs = epochs(100, quick=5)
init_model = make_model()
histories = {}
print(f"\n[옵티마이저 비교] {num_epochs} 에폭")
print(f"{'옵티마이저':<16}{'마지막 학습 MSE':>14}{'평가 RMSE':>12}")
for name, factory in optimizer_factories.items():
    model = copy.deepcopy(init_model).to(device)
    histories[name] = train(model, factory(model.parameters()), num_epochs)
    print(f"{name:<16}{histories[name][-1]:>18.5f}{rmse(model, X_test, Y_test):>14.4f}")

plt.figure(figsize=(7, 4.5))
for name, history in histories.items():
    plt.plot(history, label=name)
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("training MSE")
plt.title("Optimizers on the house price MLP")
plt.legend()
plt.grid(alpha=0.3)
save_fig("ch05", "05_optimizers")

# %%
# --- 스케줄러가 만드는 학습률 곡선 ---
# 학습 없이 optimizer.step()과 scheduler.step()만 번갈아 호출해 학습률을 기록한다.
total = 100
base_lr = 0.1


def lr_curve(make_scheduler):
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=base_lr)
    scheduler = make_scheduler(optimizer)
    lrs = []
    for _ in range(total):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    return lrs


def warmup_cosine(optimizer):
    # 처음 10 에폭은 학습률을 선형으로 올리고(warmup) 나머지는 코사인으로 내린다.
    warmup = lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=10)
    cosine = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total - 10)
    return lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[10])


schedulers = {
    "StepLR(step_size=30, gamma=0.1)": lambda o: lr_scheduler.StepLR(o, step_size=30, gamma=0.1),
    "MultiStepLR([50, 75])": lambda o: lr_scheduler.MultiStepLR(o, milestones=[50, 75], gamma=0.1),
    "ExponentialLR(gamma=0.95)": lambda o: lr_scheduler.ExponentialLR(o, gamma=0.95),
    "CosineAnnealingLR(T_max=100)": lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=total),
    "OneCycleLR(max_lr=0.1)": lambda o: lr_scheduler.OneCycleLR(o, max_lr=0.1, total_steps=total),
    "LinearLR warmup + Cosine": warmup_cosine,
}

fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True)
for ax, (name, make_scheduler) in zip(axes.flat, schedulers.items()):
    ax.plot(lr_curve(make_scheduler))
    ax.set_title(name, fontsize=10)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("epoch")
for ax in axes[:, 0]:
    ax.set_ylabel("learning rate")
save_fig("ch05", "05_schedulers")

# %%
# --- 스케줄러를 넣어 학습하기 ---
# 큰 학습률(0.1)로 시작하는 SGD+Momentum에 스케줄러를 붙였을 때와 아닐 때를 비교한다.
print("\n[스케줄러 적용] SGD(lr=0.1, momentum=0.9)")
scheduled = {
    "고정 학습률": None,
    "StepLR": lambda o: lr_scheduler.StepLR(o, step_size=max(num_epochs // 3, 1), gamma=0.1),
    "CosineAnnealingLR": lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=num_epochs),
}
for name, make_scheduler in scheduled.items():
    model = copy.deepcopy(init_model).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = make_scheduler(optimizer) if make_scheduler else None
    history = train(model, optimizer, num_epochs, scheduler)
    last_lr = optimizer.param_groups[0]["lr"]
    print(
        f"{name:<18} 마지막 학습 MSE {history[-1]:.5f} | "
        f"평가 RMSE {rmse(model, X_test, Y_test):.4f} | 마지막 학습률 {last_lr:.2e}"
    )

# ReduceLROnPlateau는 에폭 수가 아니라 검증 손실을 보고 학습률을 낮추므로 호출 방식이 다르다.
#   scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=10)
#   scheduler.step(val_loss)

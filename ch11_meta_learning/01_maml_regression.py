"""11.2 MAML - 회귀 문제 (사인 함수 few-shot 회귀)

진폭과 위상이 제각각인 사인 함수 y = a·sin(x + b) 들을 과제(task)로 삼아,
"점 K개만 보고 경사하강 몇 번이면 그 함수에 맞춰지는 초깃값"을 MAML로 학습한다.
내부 루프(과제별 적응)와 외부 루프(초깃값 갱신)를 torch.func.functional_call 로 구현하고,
학습된 초깃값과 무작위 초깃값이 새 과제에 얼마나 빨리 적응하는지 비교한다.

실행: uv run python ch11_meta_learning/01_maml_regression.py
"""

# %%
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call

from ptintro import QUICK, get_device, save_fig, set_seed

# 40 노드짜리 MLP라 CPU로도 충분히 빠르다.
device = get_device()

# %%
# 하이퍼파라미터
K = 5  # K-shot: 과제마다 서포트 점 K개, 쿼리 점 K개
META_BATCH = 25  # 외부 루프 한 번에 쓰는 과제 수
INNER_LR = 0.01  # 내부 루프(과제 적응) 학습률
OUTER_LR = 1e-3  # 외부 루프(초깃값 갱신) 학습률
INNER_STEPS = 1  # 학습 때 내부 루프 경사하강 횟수
# True 면 1차 근사(FOMAML): 내부 루프 기울기를 상수로 취급해 2차 미분을 생략한다.
FIRST_ORDER = False
# 교재는 과제 2,000개를 고정해 두고 201번 갱신한다. 여기서는 매번 새 과제를 뽑는다.
META_ITERS = 100 if QUICK else 5000
TEST_TASKS = 20 if QUICK else 200
TEST_STEPS = [0, 1, 5, 10]  # 메타 테스트에서 비교할 경사하강 횟수

X_RANGE = 5.0  # x ∈ [-5, 5]


# %%
# 과제 분포: y = a·sin(x + b), a ∈ [0.4, 4.4], b ∈ [0, π] (교재와 같은 범위)
def sample_task():
    """과제 하나 = 사인 함수 하나. 진폭 a 와 위상 b 를 뽑는다."""
    a = 4 * (torch.rand(1) + 0.1)
    b = torch.pi * torch.rand(1)
    return a, b


def sample_points(a, b, n):
    """과제 (a, b) 에서 점 n개를 뽑아 x, y 를 (n, 1) 텐서로 돌려준다."""
    x = X_RANGE * (2 * torch.rand(n, 1) - 1)
    return x.to(device), (a * torch.sin(x + b)).to(device)


# %%
# 모델: 은닉층 2개(40 노드)짜리 MLP. 교재처럼 가중치를 받는 forward 를 따로 만들 필요가 없다.
class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 1)
        )

    def forward(self, x):
        return self.net(x)


# %%
# 파라미터를 바꿔 끼운 순전파. functional_call 은 모듈에 들어 있는 파라미터 대신
# 넘겨준 params({이름: 텐서} 딕셔너리)로 계산한다. 모델 객체의 가중치는 그대로 남는다.
def loss_with_params(model, params, x, y):
    return F.mse_loss(functional_call(model, params, (x,)), y)


# %%
# 내부 루프: 서포트 세트로 경사하강을 몇 번 해서 "적응된 파라미터"를 만든다.
# 모델의 실제 파라미터는 건드리지 않고, 이름 → 텐서 딕셔너리만 새로 만든다.
def adapt(model, params, x_support, y_support, steps, first_order=False):
    for _ in range(steps):
        loss = loss_with_params(model, params, x_support, y_support)
        # create_graph=True 여야 "기울기를 구하는 과정" 자체가 계산 그래프에 남아서
        # 외부 루프가 그 과정까지 미분(2차 미분)할 수 있다.
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=not first_order)
        params = {name: p - INNER_LR * g for (name, p), g in zip(params.items(), grads)}
    return params


# %%
def task_query_loss(model):
    """과제 하나를 뽑아 [서포트로 적응 → 쿼리 손실]을 계산한다. 손실은 초깃값 θ 까지 미분된다."""
    a, b = sample_task()
    x_s, y_s = sample_points(a, b, K)  # 서포트: 적응에 쓰는 점
    x_q, y_q = sample_points(a, b, K)  # 쿼리: 적응이 잘 됐는지 재는 점

    theta = dict(model.named_parameters())  # 현재 초깃값 θ
    theta_task = adapt(model, theta, x_s, y_s, INNER_STEPS, FIRST_ORDER)  # θ' (내부 루프)
    return loss_with_params(model, theta_task, x_q, y_q)


def meta_step(model, optimizer):
    """외부 루프 한 번: 과제 여러 개의 쿼리 손실 평균으로 초깃값 θ 를 갱신한다."""
    meta_loss = sum(task_query_loss(model) for _ in range(META_BATCH)) / META_BATCH
    optimizer.zero_grad()
    meta_loss.backward()  # θ' 를 거쳐 θ 까지 역전파
    optimizer.step()
    return meta_loss.item()


def meta_train(model, n_iters=META_ITERS):
    """외부 루프를 n_iters 번 돌리고 쿼리 손실 기록을 돌려준다."""
    optimizer = torch.optim.Adam(model.parameters(), lr=OUTER_LR)
    model.train()
    loss_history = []
    for it in range(1, n_iters + 1):
        loss_history.append(meta_step(model, optimizer))
        if it % max(1, n_iters // 10) == 0:
            recent = sum(loss_history[-100:]) / len(loss_history[-100:])
            print(f"[{it:5d}/{n_iters}] 쿼리 손실(최근 100회 평균): {recent:.4f}")
    return loss_history


# %%
# 메타 테스트: 처음 보는 과제에서 서포트 점 K개로 n번 경사하강한 뒤의 예측을 구한다.
def predict_after_adaptation(model, x_support, y_support, x_eval, steps):
    model.eval()
    params = dict(model.named_parameters())
    # 평가 때는 2차 미분이 필요 없다(first_order=True). 다만 적응 자체에 기울기가 필요하므로
    # 적응 구간은 no_grad 로 감싸지 않는다.
    params = adapt(model, params, x_support, y_support, steps, first_order=True)
    with torch.no_grad():
        return functional_call(model, params, (x_eval,))


def meta_test(models, n_tasks=TEST_TASKS, step_list=TEST_STEPS):
    """새 과제 n_tasks 개에서, 모델별·경사하강 횟수별 평균 쿼리 MSE 를 구한다.

    models: {이름: 모델}. 모든 모델을 같은 과제로 비교한다.
    """
    errors = {name: torch.zeros(len(step_list)) for name in models}
    for _ in range(n_tasks):
        a, b = sample_task()
        x_s, y_s = sample_points(a, b, K)
        x_q, y_q = sample_points(a, b, 100)
        for name, net in models.items():
            for i, steps in enumerate(step_list):
                pred = predict_after_adaptation(net, x_s, y_s, x_q, steps)
                errors[name][i] += F.mse_loss(pred, y_q).item() / n_tasks
    return errors


def print_errors(errors, n_tasks=TEST_TASKS, step_list=TEST_STEPS):
    print(f"\n새 과제 {n_tasks}개 평균 MSE ({K}-shot, 내부 학습률 {INNER_LR})")
    print("경사하강 횟수 " + "".join(f"{s:>9d}" for s in step_list))
    for name, err in errors.items():
        print(f"{name:<10}" + "".join(f"{e:9.3f}" for e in err.tolist()))


# %%
# 그림
def plot_tasks(n=5):
    """과제(사인 함수) 몇 개를 그려 과제 분포를 본다."""
    plt.figure(figsize=(8, 4))
    grid = torch.linspace(-X_RANGE, X_RANGE, 200)
    for _ in range(n):
        a, b = sample_task()
        plt.plot(grid, a * torch.sin(grid + b))
    plt.title("Sampled tasks: y = a sin(x + b)")
    save_fig("ch11", "maml_regression_tasks")


def plot_loss(loss_history):
    window = min(50, len(loss_history))
    smooth = torch.tensor(loss_history).unfold(0, window, 1).mean(dim=1)
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history, alpha=0.3, label="meta loss")
    plt.plot(range(window - 1, len(loss_history)), smooth, label=f"moving average ({window})")
    plt.xlabel("meta iteration")
    plt.ylabel("query MSE after adaptation")
    plt.legend()
    save_fig("ch11", "maml_regression_loss")


def plot_adaptation(models, a, b):
    """과제 (a, b) 하나에서 모델별로 적응 전후(0, 1, 10번)의 곡선을 그린다."""
    x_s, y_s = sample_points(a, b, K)
    x_grid = torch.linspace(-X_RANGE, X_RANGE, 200).view(-1, 1).to(device)
    y_true = a.to(device) * torch.sin(x_grid + b.to(device))

    _, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4), sharey=True)
    for ax, (title, net) in zip(axes, models.items()):
        ax.plot(x_grid.cpu(), y_true.cpu(), "r--", label="ground truth")
        ax.plot(x_s.cpu(), y_s.cpu(), "g^", markersize=9, label=f"support points (K={K})")
        for steps, style in ((0, ":"), (1, "-."), (10, "-")):
            pred = predict_after_adaptation(net, x_s, y_s, x_grid, steps)
            ax.plot(x_grid.cpu(), pred.cpu(), style, color="tab:blue", label=f"{steps} grad steps")
        ax.set_title(title)
        ax.legend(fontsize=8)
    save_fig("ch11", "maml_regression_adaptation")


# %%
def main():
    set_seed(0)
    print(f"장치: {device}")
    plot_tasks()

    # 메타 학습
    model = Regressor().to(device)
    loss_history = meta_train(model)
    plot_loss(loss_history)

    # 메타 테스트: 메타 학습을 하지 않은 무작위 초깃값과 비교한다.
    set_seed(1)
    random_model = Regressor().to(device)
    print_errors(meta_test({"MAML": model, "무작위 초깃값": random_model}))

    # 과제 하나(a = 3, b = π/2)를 정해 적응 전후의 곡선을 그려 본다.
    set_seed(3)
    a, b = torch.tensor([3.0]), torch.tensor([torch.pi / 2])
    plot_adaptation({"MAML init": model, "Random init": random_model}, a, b)


if __name__ == "__main__":
    main()

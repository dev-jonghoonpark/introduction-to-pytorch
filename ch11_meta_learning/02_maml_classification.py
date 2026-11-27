"""11.3 MAML - 분류 문제 (CIFAR-100, 5-way 5-shot)

CIFAR-100의 100개 클래스를 메타 학습용 60 / 검증용 20 / 테스트용 20 으로 나누고,
"클래스 5개를 5장씩만 보고 구분하기"라는 과제를 계속 새로 뽑아 MAML로 초깃값을 학습한다.
메타 테스트에서는 학습 때 본 적 없는 클래스로 과제를 만들어,
MAML 초깃값과 무작위 초깃값이 서포트 25장만으로 얼마나 적응하는지 비교한다.

실행: uv run python ch11_meta_learning/02_maml_classification.py
"""

# %%
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.func import functional_call

from ptintro import DATA_DIR, MODEL_DIR, QUICK, get_device, save_fig, set_seed

set_seed(0)
device = get_device()
print(f"장치: {device}")

# %%
# 하이퍼파라미터
N_WAY = 5  # 과제 하나에 들어가는 클래스 수
K_SHOT = 5  # 클래스당 서포트 이미지 수
K_QUERY = 5  # 클래스당 쿼리 이미지 수 (교재와 같다)
META_BATCH = 4  # 외부 루프 한 번에 쓰는 과제 수
INNER_LR = 0.05  # 내부 루프 학습률 (교재는 1e-3)
INNER_STEPS = 1  # 학습 때 내부 루프 경사하강 횟수 (교재와 같다)
OUTER_LR = 1e-3
# True 면 1차 근사(FOMAML). 2차 미분을 건너뛰어 과제당 계산이 30~40% 줄어든다.
FIRST_ORDER = False
# 교재는 과제 300개를 묶어 501번 갱신한다(GPU 기준). CPU에서도 몇 분에 끝나도록 크게 줄였다.
META_ITERS = 8 if QUICK else 300
VAL_EVERY = 4 if QUICK else 50
VAL_TASKS = 4 if QUICK else 20
TEST_TASKS = 4 if QUICK else 40  # 교재는 100
TEST_INNER_STEPS = 5  # 메타 테스트 때 내부 루프 횟수
FINETUNE_STEPS = 5 if QUICK else 30  # 교재식 비교(Adam 미세 조정) 횟수. 교재는 101
MODEL_PATH = MODEL_DIR / "cifar100_maml.pth"

# %%
# 데이터: CIFAR-100 학습 세트(클래스당 500장)를 통째로 텐서로 들고 있다가 과제를 뽑아 쓴다.
cifar = torchvision.datasets.CIFAR100(root=DATA_DIR, train=True, download=True)
images = torch.from_numpy(cifar.data).permute(0, 3, 1, 2)  # uint8, (50000, 3, 32, 32)
labels = torch.tensor(cifar.targets)
class_indices = [torch.where(labels == c)[0] for c in range(100)]

# 메타 학습/검증/테스트는 "클래스"가 겹치지 않게 나눈다. 테스트 과제는 처음 보는 클래스로만 만든다.
class_order = torch.randperm(100).tolist()
train_classes, val_classes, test_classes = class_order[:60], class_order[60:80], class_order[80:]


def sample_task(classes, k_query=K_QUERY):
    """N-way K-shot 과제 하나를 뽑는다. 레이블은 과제 안에서 0 ~ N_WAY-1 로 새로 매긴다."""
    chosen = [classes[i] for i in torch.randperm(len(classes))[:N_WAY]]
    support, query = [], []
    for c in chosen:
        idx = class_indices[c][torch.randperm(500)[: K_SHOT + k_query]]
        support.append(idx[:K_SHOT])
        query.append(idx[K_SHOT:])

    def to_batch(index_groups, per_class):
        x = images[torch.cat(index_groups)].float().div(255).sub(0.5).div(0.5)
        y = torch.arange(N_WAY).repeat_interleave(per_class)
        return x.to(device), y.to(device)

    return to_batch(support, K_SHOT), to_batch(query, k_query), chosen


# %%
# 과제 하나를 그려 본다: 위는 서포트(클래스당 1장만), 아래는 같은 클래스의 쿼리
(x_s, y_s), (x_q, y_q), chosen = sample_task(train_classes)
print(f"서포트 {tuple(x_s.shape)}, 쿼리 {tuple(x_q.shape)}, 레이블 {y_s.tolist()}")
fig, axes = plt.subplots(2, N_WAY, figsize=(2 * N_WAY, 4.4))
for j in range(N_WAY):
    for row, x in enumerate((x_s, x_q)):
        img = x[j * K_SHOT].cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5
        axes[row, j].imshow(img)
        axes[row, j].axis("off")
    axes[0, j].set_title(f"{j}: {cifar.classes[chosen[j]]}", fontsize=9)
fig.suptitle("support (top) / query (bottom)")
save_fig("ch11", "maml_classification_task")


# %%
# 모델: MAML 논문에서 쓰는 Conv-4 (합성곱 → 배치 정규화 → ReLU → 풀링 블록 4개 + 전결합 1층).
# 교재의 CNN(합성곱 5층 + 전결합 2층, 배치 정규화 없음)은 내부 루프의 경사하강 한두 번으로는
# 출력이 거의 움직이지 않아 손실이 ln 5 ≈ 1.609 에서 내려가지 않았다. 그래서 구조를 바꿨다.
def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        # 과제마다 데이터 분포가 달라 이동 평균이 의미가 없다. 항상 현재 배치의 통계로 정규화한다
        # (track_running_stats=False 이면 eval() 에서도 배치 통계를 쓴다).
        nn.BatchNorm2d(out_channels, track_running_stats=False),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self, n_way, width=32):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, width),  # 32×32 → 16×16
            conv_block(width, width),  # → 8×8
            conv_block(width, width),  # → 4×4
            conv_block(width, width),  # → 2×2
        )
        self.classifier = nn.Linear(width * 2 * 2, n_way)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


# %%
# 내부 루프: 서포트 세트로 경사하강해 과제에 맞춘 파라미터 θ' 를 만든다.
# 교재는 parameterised() 라는 함수형 순전파를 층마다 손으로 다시 썼지만,
# functional_call 을 쓰면 모델 정의를 그대로 두고 파라미터만 바꿔 끼울 수 있다.
def adapt(model, params, x_support, y_support, steps, first_order=False):
    for _ in range(steps):
        loss = F.cross_entropy(functional_call(model, params, (x_support,)), y_support)
        # create_graph=True: 기울기 계산 과정까지 그래프에 남겨 외부 루프에서 2차 미분한다.
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=not first_order)
        params = {name: p - INNER_LR * g for (name, p), g in zip(params.items(), grads)}
    return params


def evaluate_adaptation(model, tasks, steps):
    """내부 루프로 적응한 뒤의 쿼리 정확도(%)를 과제별로 구한다."""
    model.eval()
    accs = []
    for (x_s, y_s), (x_q, y_q), _ in tasks:
        params = adapt(model, dict(model.named_parameters()), x_s, y_s, steps, first_order=True)
        with torch.no_grad():
            pred = functional_call(model, params, (x_q,)).argmax(dim=1)
        accs.append((pred == y_q).float().mean().item() * 100)
    return accs


# %%
# 외부 루프: 과제마다 [적응 → 쿼리 손실]을 계산하고, 그 손실을 적응 전 초깃값 θ 로 미분한다.
model = CNN(N_WAY).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=OUTER_LR)

set_seed(1)
val_tasks = [sample_task(val_classes, k_query=15) for _ in range(VAL_TASKS)]  # 검증 과제는 고정

loss_history, val_history = [], []
best_acc = 0.0
MODEL_DIR.mkdir(parents=True, exist_ok=True)

for it in range(1, META_ITERS + 1):
    model.train()
    optimizer.zero_grad()
    meta_loss = 0.0
    for _ in range(META_BATCH):
        (x_s, y_s), (x_q, y_q), _ = sample_task(train_classes)

        theta = dict(model.named_parameters())
        theta_task = adapt(model, theta, x_s, y_s, INNER_STEPS, FIRST_ORDER)  # 내부 루프
        query_loss = F.cross_entropy(functional_call(model, theta_task, (x_q,)), y_q)

        # 과제별로 바로 역전파해 기울기를 누적하면(.grad 에 더해진다) 과제들의 손실을 모두 더해
        # 한 번에 역전파하는 교재 방식과 결과가 같으면서, 계산 그래프를 과제마다 비울 수 있다.
        (query_loss / META_BATCH).backward()
        meta_loss += query_loss.item() / META_BATCH
    optimizer.step()
    loss_history.append(meta_loss)

    if it % VAL_EVERY == 0:
        val_acc = float(np.mean(evaluate_adaptation(model, val_tasks, TEST_INNER_STEPS)))
        val_history.append((it, val_acc))
        recent = float(np.mean(loss_history[-VAL_EVERY:]))
        saved = ""
        if val_acc >= best_acc:  # 검증 정확도가 가장 좋은 초깃값을 저장한다
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            saved = "  → 저장"
        print(f"[{it:4d}/{META_ITERS}] 쿼리 손실 {recent:.3f}, 검증 정확도 {val_acc:.2f}%{saved}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(loss_history)
axes[0].set_xlabel("meta iteration")
axes[0].set_title("query loss after adaptation")
axes[1].plot(*zip(*val_history), "o-")
axes[1].axhline(100 / N_WAY, color="gray", linestyle="--", label="chance")
axes[1].set_xlabel("meta iteration")
axes[1].set_title("meta-validation accuracy (%)")
axes[1].legend()
save_fig("ch11", "maml_classification_training")


# %%
# 메타 테스트: 학습에 쓰지 않은 20개 클래스에서 과제를 뽑는다.
def finetune_accuracy(init_model, tasks, steps):
    """교재 방식의 비교: 모델을 복사해 서포트 세트로 Adam 미세 조정을 한 뒤 쿼리 정확도를 잰다."""
    accs = []
    for (x_s, y_s), (x_q, y_q), _ in tasks:
        net = copy.deepcopy(init_model)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        net.train()
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(net(x_s), y_s).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            accs.append((net(x_q).argmax(dim=1) == y_q).float().mean().item() * 100)
    return accs


def report(name, accs):
    mean, ci = np.mean(accs), 1.96 * np.std(accs) / np.sqrt(len(accs))  # 95% 신뢰 구간
    print(f"  {name:<34} {mean:5.2f}% ± {ci:.2f}")
    return mean


set_seed(2)
test_tasks = [sample_task(test_classes, k_query=15) for _ in range(TEST_TASKS)]

model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
set_seed(3)
scratch = CNN(N_WAY).to(device)  # 메타 학습을 하지 않은 무작위 초깃값

print(
    f"\n메타 테스트: 처음 보는 클래스의 {N_WAY}-way {K_SHOT}-shot 과제 {TEST_TASKS}개 (우연 수준 20%)"
)
results = {
    f"MAML + SGD {TEST_INNER_STEPS} steps": evaluate_adaptation(
        model, test_tasks, TEST_INNER_STEPS
    ),
    f"random + SGD {TEST_INNER_STEPS} steps": evaluate_adaptation(
        scratch, test_tasks, TEST_INNER_STEPS
    ),
    f"MAML + Adam {FINETUNE_STEPS} steps": finetune_accuracy(model, test_tasks, FINETUNE_STEPS),
    f"random + Adam {FINETUNE_STEPS} steps": finetune_accuracy(scratch, test_tasks, FINETUNE_STEPS),
}
means = [report(name, accs) for name, accs in results.items()]

plt.figure(figsize=(8, 4))
plt.bar(list(results), means, color=["tab:blue", "tab:gray", "tab:blue", "tab:gray"])
plt.axhline(100 / N_WAY, color="k", linestyle="--", label="chance")
plt.ylabel("query accuracy (%)")
plt.xticks(rotation=15)
plt.legend()
save_fig("ch11", "maml_classification_test")

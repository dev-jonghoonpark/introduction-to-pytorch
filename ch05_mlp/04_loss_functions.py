"""5.3 손실 함수

L1Loss(MAE), MSELoss, CrossEntropyLoss를 작은 예에 적용하고 정의대로 직접 계산한 값과 비교한다.
특히 CrossEntropyLoss는 확률이 아니라 logits를 입력으로 받고 내부에서 log-softmax를
수행한다는 점(= LogSoftmax + NLLLoss)을 확인한다. (교재에는 노트북이 없어 새로 만든 예제다.)

실행: uv run python ch05_mlp/04_loss_functions.py
"""

# %%
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from ptintro import save_fig

# %%
# --- 회귀용 손실: MAE(L1)와 MSE ---
pred = torch.tensor([2.5, 0.0, 2.0, 8.0])
target = torch.tensor([3.0, -0.5, 2.0, 7.0])

mae = nn.L1Loss()(pred, target)
mse = nn.MSELoss()(pred, target)
print("[회귀 손실]")
print(f"L1Loss  : {mae.item():.4f} | 직접 계산 {(pred - target).abs().mean().item():.4f}")
print(f"MSELoss : {mse.item():.4f} | 직접 계산 {((pred - target) ** 2).mean().item():.4f}")
print(f"RMSE    : {torch.sqrt(mse).item():.4f}  (MSE에 제곱근)")

# reduction 인자로 평균/합/원소별 값을 고른다. (옛 size_average, reduce 인자를 대체)
print(f"reduction='sum' : {nn.MSELoss(reduction='sum')(pred, target).item():.4f}")
print(f"reduction='none': {nn.MSELoss(reduction='none')(pred, target).tolist()}")

# %%
# 이상치에 대한 민감도: 오차 하나가 커지면 MSE는 제곱으로, MAE는 선형으로 커진다.
outlier_pred = pred.clone()
outlier_pred[3] = 17.0  # 오차 1 → 10
print(f"이상치 포함 시 MAE {mae.item():.3f} → {F.l1_loss(outlier_pred, target).item():.3f}")
print(f"이상치 포함 시 MSE {mse.item():.3f} → {F.mse_loss(outlier_pred, target).item():.3f}")

# 오차 크기에 따른 손실 모양. Huber는 작은 오차에서 MSE, 큰 오차에서 MAE처럼 동작한다.
error = torch.linspace(-3, 3, 301)
zero = torch.zeros_like(error)
plt.figure(figsize=(6, 4))
losses = {
    "L1 (MAE)": F.l1_loss(error, zero, reduction="none"),
    "L2 (MSE)": F.mse_loss(error, zero, reduction="none"),
    "Huber": F.huber_loss(error, zero, reduction="none", delta=1.0),
}
for name, values in losses.items():
    plt.plot(error.numpy(), values.numpy(), "--" if name == "Huber" else "-", label=name)
plt.xlabel("prediction - target")
plt.ylabel("loss")
plt.ylim(0, 4)
plt.legend()
plt.grid(alpha=0.3)
save_fig("ch05", "04_regression_losses")

# %%
# --- 분류용 손실: CrossEntropyLoss ---
# 입력은 softmax를 거치지 않은 logits (배치 3개, 클래스 3개), 정답은 클래스 번호(정수)다.
logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3], [1.2, 0.2, 3.0]])
labels = torch.tensor([0, 1, 0])  # 세 번째 샘플은 모델이 틀린 경우(2번 클래스 점수가 가장 높다)

ce = nn.CrossEntropyLoss()(logits, labels)

# 직접 계산 1: 정의 그대로. softmax 확률에서 정답 클래스의 확률만 골라 -log를 취해 평균한다.
probs = torch.softmax(logits, dim=1)
picked = probs[torch.arange(len(labels)), labels]
manual = -torch.log(picked).mean()

# 직접 계산 2: CrossEntropyLoss = LogSoftmax + NLLLoss
log_probs = F.log_softmax(logits, dim=1)
nll = nn.NLLLoss()(log_probs, labels)

print("\n[교차 엔트로피]")
print(f"softmax 확률:\n{probs}")
print(f"정답 클래스의 확률: {picked.tolist()}")
print(f"샘플별 손실(-log p): {F.cross_entropy(logits, labels, reduction='none').tolist()}")
print(f"CrossEntropyLoss(logits)  : {ce.item():.6f}")
print(f"직접 계산 -log(softmax)   : {manual.item():.6f}")
print(f"LogSoftmax + NLLLoss      : {nll.item():.6f}")

# %%
# 흔한 실수: 모델 끝에 softmax를 넣고 그 확률을 CrossEntropyLoss에 넘기는 것.
# 오류는 나지 않지만 softmax가 두 번 적용되어 손실 값이 달라지고 기울기도 작아진다.
wrong = nn.CrossEntropyLoss()(probs, labels)
print(f"확률을 넣은 잘못된 사용  : {wrong.item():.6f}  (올바른 값 {ce.item():.6f})")

z = logits.clone().requires_grad_()
g_right = torch.autograd.grad(F.cross_entropy(z, labels), z)[0]
g_wrong = torch.autograd.grad(F.cross_entropy(torch.softmax(z, dim=1), labels), z)[0]
print(f"logits에 대한 기울기 크기: 올바른 사용 {g_right.norm().item():.4f}")
print(f"                           softmax 두 번 {g_wrong.norm().item():.4f}")

# %%
# log_softmax를 쓰는 이유: softmax 뒤에 log를 따로 취하면 큰 logit에서 수치가 깨진다.
big = torch.tensor([[1000.0, 0.0, -1000.0]])
print(f"\nlog(softmax(x)) : {torch.log(torch.softmax(big, dim=1)).tolist()}")  # -inf 발생
print(f"log_softmax(x)  : {F.log_softmax(big, dim=1).tolist()}")

# %%
# 정답을 클래스 번호 대신 확률 분포(원-핫, 소프트 라벨)로 줄 수도 있다.
one_hot = F.one_hot(labels, num_classes=3).float()
print(f"\n원-핫 정답으로 계산       : {nn.CrossEntropyLoss()(logits, one_hot).item():.6f}")

# label_smoothing: 정답 확률을 1-ε로 낮추고 ε을 모든 클래스에 고르게 나눈다(9장에서 다시 다룬다).
eps = 0.1
smoothed = one_hot * (1 - eps) + eps / 3
ls = nn.CrossEntropyLoss(label_smoothing=eps)(logits, labels)
print(f"label_smoothing=0.1       : {ls.item():.6f}")
print(f"직접 만든 소프트 라벨     : {-(smoothed * log_probs).sum(dim=1).mean().item():.6f}")

# %%
# 이진 분류: BCEWithLogitsLoss도 logits를 받아 내부에서 sigmoid를 적용한다.
bin_logits = torch.tensor([0.8, -1.2, 2.0])
bin_labels = torch.tensor([1.0, 0.0, 0.0])
p = torch.sigmoid(bin_logits)
bce_manual = -(bin_labels * torch.log(p) + (1 - bin_labels) * torch.log(1 - p)).mean()
print("\n[이진 교차 엔트로피]")
print(f"BCEWithLogitsLoss(logits) : {nn.BCEWithLogitsLoss()(bin_logits, bin_labels).item():.6f}")
print(f"BCELoss(sigmoid(logits))  : {nn.BCELoss()(p, bin_labels).item():.6f}")
print(f"직접 계산                 : {bce_manual.item():.6f}")

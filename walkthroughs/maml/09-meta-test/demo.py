import torch
import torch.nn.functional as F
from maml import (
    META_ITERS,
    TEST_STEPS,
    X_RANGE,
    K,
    Regressor,
    meta_test,
    meta_train,
    predict_after_adaptation,
    print_errors,
    sample_points,
    sample_task,
)

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

N_ITERS = 1500

print(
    f"※ 완성본은 메타 학습을 {META_ITERS:,}번 한다. 이 demo는 1분 안에 끝나도록 {N_ITERS:,}번으로 줄였다"
)
print()

print(f"0) 메타 학습 {N_ITERS:,}번")
torch.manual_seed(0)
model = Regressor()
meta_train(model, n_iters=N_ITERS)
torch.manual_seed(1)
random_model = Regressor()  # 메타 학습을 하지 않은 무작위 초깃값
trained = [p.detach().clone() for p in model.parameters()]
print()

print("1) 처음 보는 과제 하나: predict_after_adaptation(model, x_s, y_s, x_eval, steps)")
a, b = sample_task()
x_s, y_s = sample_points(a, b, K)
x_q, y_q = sample_points(a, b, 100)
print(
    f"   과제: a = {a.item():.2f}, b = {b.item():.2f}   서포트 {tuple(x_s.shape)}, 평가할 점 {tuple(x_q.shape)}"
)
pred = predict_after_adaptation(model, x_s, y_s, x_q, 1)
print(f"   돌려받은 예측 {tuple(pred.shape)}, requires_grad = {pred.requires_grad}")
print("   걸음        MAML    무작위 초깃값")
for steps in TEST_STEPS:
    e1 = F.mse_loss(predict_after_adaptation(model, x_s, y_s, x_q, steps), y_q).item()
    e2 = F.mse_loss(predict_after_adaptation(random_model, x_s, y_s, x_q, steps), y_q).item()
    print(f"   {steps:4d}   {e1:9.3f}   {e2:10.3f}")
print()

print("2) 새 과제 200개의 평균: meta_test → print_errors")
errors = meta_test({"MAML": model, "무작위 초깃값": random_model}, n_tasks=200)
print_errors(errors, n_tasks=200)
m, r = errors["MAML"], errors["무작위 초깃값"]
print()
print(
    f"   → MAML 은 한 걸음에 {m[0]:.3f} → {m[1]:.3f} (처음의 {m[1] / m[0]:.0%}). 무작위 초깃값은 {r[0]:.3f} → {r[1]:.3f} (처음의 {r[1] / r[0]:.0%})"
)
print(f"   → 10걸음 뒤: MAML {m[3]:.3f}, 무작위 초깃값 {r[3]:.3f}")
print()

print("3) 메타 테스트는 모델을 고치지 않는다")
change = max((p - q).abs().max().item() for p, q in zip(model.parameters(), trained))
print(f"   과제 201개에 적응시킨 뒤 모델 가중치 변화: {change:.1e}")
print(
    "   → 적응은 여전히 딕셔너리(θ′)에서만 일어난다. 학습된 초깃값 θ 는 다음 과제에도 그대로 쓴다"
)
print()

print("4) 0걸음일 때의 오차는 왜 0이 아닌가: 과제를 모르면 하나의 곡선밖에 낼 수 없다")
torch.manual_seed(2)
zero = mean_curve = maml0 = 0.0
n = 2000
for _ in range(n):
    a, b = sample_task()
    x, y = sample_points(a, b, 100)
    with torch.no_grad():
        zero += F.mse_loss(torch.zeros_like(y), y).item() / n
        # 모든 과제의 평균 곡선: a 의 평균 2.4, sin(x + b) 를 b 에 대해 평균하면 (2/π)·cos(x)
        mean_curve += F.mse_loss(2.4 * (2 / torch.pi) * torch.cos(x), y).item() / n
        maml0 += F.mse_loss(model(x), y).item() / n
print(f"   과제 {n:,}개에서 잰 MSE")
print(f"   항상 0 을 내기                       {zero:.3f}")
print(
    f"   모든 과제의 평균 곡선 1.53·cos(x)    {mean_curve:.3f}   ← 과제를 보지 않고 낼 수 있는 가장 좋은 답"
)
print(f"   MAML 초깃값 그대로(0걸음)            {maml0:.3f}")
grid = torch.linspace(-X_RANGE, X_RANGE, 200).view(-1, 1)
with torch.no_grad():
    gap = F.mse_loss(model(grid), 2.4 * (2 / torch.pi) * torch.cos(grid)).item()
print(f"   MAML 초깃값의 곡선과 평균 곡선 사이의 MSE: {gap:.3f}")

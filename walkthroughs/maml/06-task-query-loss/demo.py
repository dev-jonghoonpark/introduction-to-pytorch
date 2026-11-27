import maml
import torch
from maml import (
    INNER_STEPS,
    K,
    Regressor,
    adapt,
    loss_with_params,
    sample_points,
    sample_task,
    task_query_loss,
)

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
torch.manual_seed(1)

model = Regressor()
before = [p.detach().clone() for p in model.parameters()]


def model_change():
    return max((p - q).abs().max().item() for p, q in zip(model.parameters(), before))


def grad_norm():
    return torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()


print("1) task_query_loss 가 하는 일을 한 줄씩 따라가기")
torch.manual_seed(0)
a, b = sample_task()
x_s, y_s = sample_points(a, b, K)
x_q, y_q = sample_points(a, b, K)
theta = dict(model.named_parameters())
theta_task = adapt(model, theta, x_s, y_s, INNER_STEPS)
print(
    f"   과제: a = {a.item():.2f}, b = {b.item():.2f}   서포트 {tuple(x_s.shape)}, 쿼리 {tuple(x_q.shape)} (같은 과제, 다른 점)"
)
print("                    적응 전(θ)   적응 후(θ′)")
with torch.no_grad():
    print(
        f"   서포트 손실     {loss_with_params(model, theta, x_s, y_s).item():9.4f}   {loss_with_params(model, theta_task, x_s, y_s).item():10.4f}   ← 이 손실을 줄이는 쪽으로 걸었으니 준다"
    )
    print(
        f"   쿼리 손실       {loss_with_params(model, theta, x_q, y_q).item():9.4f}   {loss_with_params(model, theta_task, x_q, y_q).item():10.4f}   ← 적응에 쓰지 않은 점에서 잰 값"
    )
print("   → 함수가 돌려주는 것은 오른쪽 아래 칸, '적응 후의 쿼리 손실' 하나다")
with torch.no_grad():
    if loss_with_params(model, theta_task, x_q, y_q) > loss_with_params(model, theta, x_q, y_q):
        print(
            "   → 이 과제에서는 적응한 뒤에 쿼리 손실이 오히려 늘었다. 무작위 초깃값에서는 서포트 5개로 간 한 걸음이"
        )
        print(
            "     다른 점에도 도움이 된다는 보장이 없다. 이 칸의 값이 작아지는 출발점을 찾는 것이 앞으로 할 일이다"
        )
print()

print("2) loss = task_query_loss(model)")
torch.manual_seed(0)  # 1번과 같은 과제, 같은 점이 뽑히게 시드를 되돌린다
loss = task_query_loss(model)
print(f"   값 {loss.item():.4f}, 모양 {tuple(loss.shape)}, grad_fn = {type(loss.grad_fn).__name__}")
print()

print("3) loss.backward(): 기울기는 θ′ 를 거쳐 모델의 파라미터(θ)에 쌓인다")
loss.backward()
for name, p in model.named_parameters():
    print(f"   {name:<13} .grad 크기 {p.grad.norm().item():8.4f}")
print(
    f"   모델 가중치가 바뀐 정도: {model_change():.1e}   ← 기울기만 구했다. 고치는 것은 다음 단계의 옵티마이저다"
)
print()

print("4) 부를 때마다 새 과제를 뽑으므로 값이 크게 흔들린다")
with_grad = [task_query_loss(model).item() for _ in range(8)]
print("   8번 부른 값:", "  ".join(f"{v:.3f}" for v in with_grad))
many = torch.tensor([task_query_loss(model).item() for _ in range(1000)])
print(f"   1,000번의 평균 {many.mean().item():.3f}, 표준편차 {many.std().item():.3f}")
means = many.view(40, 25).mean(dim=1)
print(
    f"   25개씩 묶어 평균을 내면 표준편차 {means.std().item():.3f}   ← 다음 단계가 과제 25개를 묶는 이유"
)
print()

print("5) FIRST_ORDER 상수: 같은 과제에서 5단계의 두 기울기를 고른다")
for flag in (False, True):
    maml.FIRST_ORDER = flag  # 실험용으로 모듈의 상수를 바꿔 본다
    torch.manual_seed(0)
    model.zero_grad()
    loss = task_query_loss(model)
    loss.backward()
    print(
        f"   FIRST_ORDER = {flag!s:<5} → 손실 {loss.item():.4f}, θ 의 기울기 크기 {grad_norm():.4f}"
    )
print("   → 손실은 같고 기울기만 다르다. 완성본의 기본값은 False(2차 미분까지 계산)다")

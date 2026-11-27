import torch
from maml import INNER_LR, K, Regressor, adapt, loss_with_params, sample_points, sample_task

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

# 3번에서 아주 작은 차이를 재야 해서 이 demo 만 64비트 실수(double)로 계산한다
model = Regressor().double()
theta = dict(model.named_parameters())  # 출발점 θ
a, b = sample_task()
x_s, y_s = (t.double() for t in sample_points(a, b, K))  # 서포트: 적응에 쓰는 점
x_q, y_q = (t.double() for t in sample_points(a, b, K))  # 쿼리: 적응한 뒤 손실을 재는 점


def flat(tensors):
    return torch.cat([t.flatten() for t in tensors])


def query_loss_from(start, first_order, steps=1):
    """출발점 start 에서 서포트로 적응한 뒤(θ′) 쿼리 손실을 잰다. '출발점의 함수'로 본 손실이다."""
    theta_task = adapt(model, start, x_s, y_s, steps, first_order)
    return loss_with_params(model, theta_task, x_q, y_q)


def grad_wrt_theta(first_order, steps=1):
    """그 쿼리 손실을 θ′ 가 아니라 출발점 θ 로 미분한다."""
    loss = query_loss_from(theta, first_order, steps)
    return loss.item(), flat(torch.autograd.grad(loss, list(theta.values())))


print("1) 내부 루프의 기울기 g 는 그냥 숫자인가, θ 로 다시 미분할 수 있는 값인가")
for create_graph in (False, True):
    loss = loss_with_params(model, theta, x_s, y_s)
    g = torch.autograd.grad(loss, list(theta.values()), create_graph=create_graph)[-1]
    print(
        f"   create_graph={create_graph!s:<5} → g.requires_grad = {g.requires_grad!s:<5}  "
        f"g.grad_fn = {type(g.grad_fn).__name__ if g.grad_fn else None}"
    )
print(
    f"   θ′ = θ - {INNER_LR}·g 에서 g 도 θ 로 계산한 값이다. create_graph=False 면 그 사실이 기록되지 않는다"
)
print()

print(
    "2) 같은 쿼리 손실을 출발점 θ 로 미분: first_order=True(4단계와 같은 계산) 와 False(이번 단계)"
)
loss_fo, g_fo = grad_wrt_theta(first_order=True)
loss_so, g_so = grad_wrt_theta(first_order=False)
print(
    f"   쿼리 손실          : {loss_fo:.6f} / {loss_so:.6f}   ← 손실 값은 같다. θ′ 의 값이 같기 때문이다"
)
print(f"   기울기의 크기      : {g_fo.norm().item():.6f} / {g_so.norm().item():.6f}")
print(
    f"   두 기울기의 차이   : {(g_fo - g_so).norm().item():.6f}  (크기의 {(g_fo - g_so).norm().item() / g_so.norm().item():.1%})"
)
print(f"   방향(코사인 유사도): {torch.cosine_similarity(g_fo, g_so, dim=0).item():.6f}")
print("   기울기 1,761개 중 마지막 층 가중치(net.4.weight) 앞 5개")
n = g_fo.numel()
print("     first_order=True :", "  ".join(f"{v:8.5f}" for v in g_fo[n - 41 : n - 36].tolist()))
print("     first_order=False:", "  ".join(f"{v:8.5f}" for v in g_so[n - 41 : n - 36].tolist()))
print()

print("3) 어느 쪽이 맞는 기울기인가: θ 를 실제로 조금 움직여 손실 변화를 재 본다")
print("   θ 를 방향 d 로 ±0.0001 움직인 출발점에서 [적응 → 쿼리 손실]을 처음부터 다시 계산한다")
print("   방향   실제 변화율    first_order=False   first_order=True")
eps = 1e-4
for i in range(3):
    d = torch.randn(n, dtype=torch.double)
    d = d / d.norm()
    losses = []
    for sign in (1, -1):
        moved, offset = {}, 0
        for name, p in theta.items():
            step = d[offset : offset + p.numel()].view_as(p)
            moved[name] = (p.detach() + sign * eps * step).requires_grad_()
            offset += p.numel()
        losses.append(query_loss_from(moved, first_order=True).item())
    measured = (losses[0] - losses[1]) / (2 * eps)
    print(f"   {i:4d}   {measured:11.6f}   {(g_so @ d).item():15.6f}   {(g_fo @ d).item():14.6f}")
print("   → create_graph=True 로 구한 기울기(first_order=False)가 실제 변화율과 일치한다")
print()

print("4) first_order=True 가 구한 것은 무엇인가: 'θ′ 에서의 기울기'를 그대로 θ 에 붙인 것")
theta_task = adapt(model, theta, x_s, y_s, 1, first_order=True)
leaf = {name: p.detach().requires_grad_() for name, p in theta_task.items()}  # θ′ 를 θ 와 끊는다
g_at_task = flat(torch.autograd.grad(loss_with_params(model, leaf, x_q, y_q), list(leaf.values())))
print(f"   θ′ 를 독립된 값으로 놓고 구한 기울기와의 차이: {(g_at_task - g_fo).norm().item():.1e}")
print(
    "   → g 를 상수로 보면 θ′ = θ - (상수) 라서 θ 를 1 움직이면 θ′ 도 정확히 1 움직인다. 그래서 두 기울기가 같다"
)
print(
    "   → 실제로는 θ 가 움직이면 g 도 달라진다. 그 몫까지 따지려면 g 를 θ 로 한 번 더 미분해야 한다(2차 미분)"
)
print()

print("5) 내부 걸음 수가 늘면 두 기울기의 차이도 커진다")
print("   걸음   차이(크기 대비)   코사인 유사도")
for steps in (1, 3, 5, 10):
    _, fo = grad_wrt_theta(True, steps)
    _, so = grad_wrt_theta(False, steps)
    print(
        f"   {steps:4d}   {(fo - so).norm().item() / so.norm().item():13.1%}   {torch.cosine_similarity(fo, so, dim=0).item():11.4f}"
    )

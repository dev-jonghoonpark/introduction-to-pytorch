import maml
import torch
from maml import (
    INNER_STEPS,
    META_BATCH,
    K,
    Regressor,
    loss_with_params,
    meta_step,
    sample_points,
    sample_task,
    task_query_loss,
)

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
torch.manual_seed(0)

model = Regressor()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # 모델의 파라미터 θ 를 맡긴다


def snapshot():
    return [p.detach().clone() for p in model.parameters()]


def change_since(before):
    return max((p - q).abs().max().item() for p, q in zip(model.parameters(), before))


# adapt 가 몇 번 불리는지 세려고 한 겹 감싼다 (계산은 그대로다)
calls = {"adapt": 0}
original_adapt = maml.adapt


def counting_adapt(*args, **kwargs):
    calls["adapt"] += 1
    return original_adapt(*args, **kwargs)


maml.adapt = counting_adapt

print(f"1) meta_step 의 네 줄을 하나씩 실행하며 모델 가중치를 본다 (과제 {META_BATCH}개)")
before = snapshot()
meta_loss = sum(task_query_loss(model) for _ in range(META_BATCH)) / META_BATCH
print(
    f"   쿼리 손실 {META_BATCH}개의 평균 계산   손실 {meta_loss.item():.4f}   adapt 호출 {calls['adapt']}번   모델 가중치 변화 {change_since(before):.6f}"
)
optimizer.zero_grad()
meta_loss.backward()
print(
    f"   meta_loss.backward()                                         모델 가중치 변화 {change_since(before):.6f}"
)
optimizer.step()
print(
    f"   optimizer.step()                                             모델 가중치 변화 {change_since(before):.6f}"
)
print("   → 내부 루프가 25번 도는 동안 모델은 그대로였다. 모델이 바뀐 것은 마지막 줄 한 번뿐이다")
print()

print("2) 두 겹의 루프가 각각 갱신하는 것")
print("                 몇 번                     무엇을 고치나              학습률    방법")
print(
    f"   내부 루프     과제마다 {INNER_STEPS}걸음 (25과제)    그 과제의 θ′ (딕셔너리)    {maml.INNER_LR}      θ′ = θ - lr × 기울기 (직접 계산)"
)
print(
    "   외부 루프     meta_step 마다 1번        모델의 θ                   0.001     optimizer.step() (Adam)"
)
print()

print("3) meta_step(model, optimizer) 를 5번")
calls["adapt"] = 0
for i in range(5):
    before = snapshot()
    loss = meta_step(model, optimizer)
    print(
        f"   {i + 1}번째: 쿼리 손실 평균 {loss:.4f}   모델 가중치 변화 {change_since(before):.6f}"
    )
print(f"   adapt 호출 {calls['adapt']}번 = 5 × {META_BATCH}")
print("   → 매번 새 과제 25개라 손실이 오르내린다. 한두 번으로는 줄었는지 알 수 없다")
print()


def fixed_eval():
    """고정된 과제 100개에서 '적응 전'과 '1걸음 적응 후'의 MSE 를 잰다 (점 100개씩)."""
    state = torch.get_rng_state()
    torch.manual_seed(123)
    theta = dict(model.named_parameters())
    before_adapt = after_adapt = 0.0
    for _ in range(100):
        a, b = sample_task()
        x_s, y_s = sample_points(a, b, K)
        x_q, y_q = sample_points(a, b, 100)
        theta_task = original_adapt(model, theta, x_s, y_s, 1, True)
        with torch.no_grad():
            before_adapt += loss_with_params(model, theta, x_q, y_q).item() / 100
            after_adapt += loss_with_params(model, theta_task, x_q, y_q).item() / 100
    torch.set_rng_state(state)
    return before_adapt, after_adapt


print("4) 같은 과제 100개로 재면: meta_step 을 300번 더 하기 전과 후")
print("   (완성본은 5,000번이다. 여기서는 300번으로 줄였다)")
b0, a0 = fixed_eval()
start = snapshot()
for _ in range(300):
    meta_step(model, optimizer)
b1, a1 = fixed_eval()
print("                         적응 전(θ)   1걸음 적응 후(θ′)   적응으로 줄어든 양")
print(f"   meta_step 6번 뒤      {b0:9.3f}   {a0:14.3f}   {b0 - a0:14.3f}")
print(f"   meta_step 306번 뒤    {b1:9.3f}   {a1:14.3f}   {b1 - a1:14.3f}")
print(f"   그동안 모델 가중치 변화: {change_since(start):.4f}")
print("   → θ 가 '한 걸음 가면 오차가 더 많이 줄어드는 출발점' 쪽으로 옮겨 가고 있다")

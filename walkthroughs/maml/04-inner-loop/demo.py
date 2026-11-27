import torch
from maml import INNER_LR, K, Regressor, adapt, loss_with_params, sample_points, sample_task

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

model = Regressor()
theta = dict(model.named_parameters())  # 출발점 θ
before = [p.detach().clone() for p in model.parameters()]


def model_change():
    return max((p - q).abs().max().item() for p, q in zip(model.parameters(), before))


def distance(p1, p2):
    """두 파라미터 딕셔너리 사이의 거리 (1,761개 숫자를 한 줄로 펴서 잰다)"""
    return torch.cat([(p1[n] - p2[n]).flatten() for n in p1]).norm().item()


a, b = sample_task()
x_s, y_s = sample_points(a, b, K)  # 서포트: 적응에 쓰는 점 5개
x_all, y_all = sample_points(a, b, 100)  # 같은 과제의 새 점 100개

print("1) 한 걸음 적응: theta_task = adapt(model, theta, x_s, y_s, steps=1)")
theta_task = adapt(model, theta, x_s, y_s, steps=1)
print(
    f"   돌려받은 것: {type(theta_task).__name__}, 키 {len(theta_task)}개 (θ 와 같은 이름, 같은 모양)"
)
print(f"   θ 와 θ′ 사이의 거리     : {distance(theta, theta_task):.4f}")
print(f"   모델 가중치가 바뀐 정도 : {model_change():.1e}   ← 내부 루프는 모델을 고치지 않는다")
print()

print(f"2) θ′ = θ - {INNER_LR} × (서포트 손실의 기울기) 인지 직접 계산해 비교")
loss = loss_with_params(model, theta, x_s, y_s)
grads = torch.autograd.grad(loss, list(theta.values()))
by_hand = {name: p - INNER_LR * g for (name, p), g in zip(theta.items(), grads)}
print(f"   adapt 결과와 직접 계산한 값의 거리: {distance(theta_task, by_hand):.1e}")
print()

print("3) 걸음 수를 늘리면: 매 걸음 '지금의 θ′' 에서 기울기를 다시 구해 한 번 더 간다")
print("   걸음   서포트 5개의 MSE   새 점 100개의 MSE   θ 에서 떨어진 거리")
for steps in (0, 1, 5, 10):
    params = adapt(model, theta, x_s, y_s, steps)
    with torch.no_grad():
        s = loss_with_params(model, params, x_s, y_s).item()
        q = loss_with_params(model, params, x_all, y_all).item()
    print(f"   {steps:4d}   {s:14.3f}   {q:15.3f}   {distance(theta, params):14.4f}")
print("   → 0걸음이면 θ 를 그대로 돌려준다:", adapt(model, theta, x_s, y_s, 0) is theta)
print(
    "   → 서포트 손실은 줄지만 새 점의 오차는 그대로다. 출발점 θ 가 아직 무작위 초깃값이기 때문이다 (2단계와 같은 결과)"
)
print()

print("4) 과제 3개에 각각 적응: 출발점은 모두 같은 θ, 도착점 θ′ 는 과제마다 다르다")
results = []
print("   과제   a      b      서포트 MSE (적응 전 → 후)   θ 에서 떨어진 거리")
for i in range(3):
    ta, tb = sample_task()
    xs, ys = sample_points(ta, tb, K)
    params = adapt(model, theta, xs, ys, steps=1)
    with torch.no_grad():
        s0 = loss_with_params(model, theta, xs, ys).item()
        s1 = loss_with_params(model, params, xs, ys).item()
    results.append(params)
    print(
        f"   {i:4d}   {ta.item():.2f}   {tb.item():.2f}   {s0:10.3f} → {s1:.3f}          {distance(theta, params):10.4f}"
    )
print(f"   과제 0의 θ′ 와 과제 1의 θ′ 사이의 거리: {distance(results[0], results[1]):.4f}")
print(f"   세 번 적응한 뒤 모델 가중치가 바뀐 정도: {model_change():.1e}")
print("   → θ′ 는 과제 하나를 위해 잠깐 만든 값이다. 다음 과제는 다시 θ 에서 출발한다")
print()

print("5) θ′ 는 θ 에서 계산된 값이라 계산 그래프로 이어져 있다")
w = theta_task["net.4.bias"]
print(f"   theta['net.4.bias'].is_leaf      = {theta['net.4.bias'].is_leaf}   (모델의 파라미터)")
print(f"   theta_task['net.4.bias'].is_leaf = {w.is_leaf},  grad_fn = {type(w.grad_fn).__name__}")
print("   → θ′ 로 계산한 손실을 θ 로 미분할 수 있다는 뜻이다. 다음 단계에서 그 미분을 한다")

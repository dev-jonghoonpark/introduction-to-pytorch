import torch
from maml import K, Regressor, loss_with_params, sample_points, sample_task
from torch.func import functional_call

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

model = Regressor()
a, b = sample_task()
x, y = sample_points(a, b, K)


def snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def max_change(model, before):
    return max((p - q).abs().max().item() for p, q in zip(model.parameters(), before))


print("1) 모델의 파라미터를 {이름: 텐서} 딕셔너리로 꺼내기")
theta = dict(model.named_parameters())
for name, p in theta.items():
    print(f"   {name:<13} {tuple(p.shape)}")
print(
    "   → 복사본이 아니다. 모델 안에 있는 바로 그 텐서를 이름으로 가리킬 뿐이다:",
    theta["net.0.weight"] is model.net[0].weight,
)
print()

print("2) functional_call(model, 딕셔너리, (x,)): 딕셔너리의 값으로 순전파")
out_model = model(x)
out_func = functional_call(model, theta, (x,))
print(
    f"   모델 자신의 파라미터를 넘기면 model(x) 와 같다. 최대 차이: {(out_model - out_func).abs().max().item():.1e}"
)
print()

print("3) 다른 값을 넘기면 그 값으로 계산한다. 모델은 구조(층의 순서)만 빌려준다")
other = Regressor()  # 초깃값이 다른 두 번째 모델
theta_other = dict(other.named_parameters())
before = snapshot(model)
out_swapped = functional_call(model, theta_other, (x,))
print(
    "   model(x)                              :",
    "  ".join(f"{v:7.4f}" for v in out_model.flatten().tolist()),
)
print(
    "   other(x)                              :",
    "  ".join(f"{v:7.4f}" for v in other(x).flatten().tolist()),
)
print(
    "   functional_call(model, other의 값, x) :",
    "  ".join(f"{v:7.4f}" for v in out_swapped.flatten().tolist()),
)
print(f"   그 뒤 model 의 가중치가 바뀐 정도: {max_change(model, before):.1e}   ← 그대로다")
print()

print("4) 이번 단계의 함수: loss_with_params(model, params, x, y)")
print(f"   model 의 값으로 잰 MSE: {loss_with_params(model, theta, x, y).item():.4f}")
print(f"   other 의 값으로 잰 MSE: {loss_with_params(model, theta_other, x, y).item():.4f}")
print()

print("5) 경사하강 한 걸음을 두 가지 방법으로 (학습률 0.01)")
loss = loss_with_params(model, theta, x, y)
grads = torch.autograd.grad(loss, list(theta.values()))
# (가) 새 딕셔너리를 만든다. 모델은 건드리지 않는다
theta_new = {name: p - 0.01 * g for (name, p), g in zip(theta.items(), grads)}
out_dict = functional_call(model, theta_new, (x,))
changed_a = max_change(model, before)
# (나) 옵티마이저로 모델을 직접 고친다
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
optimizer.zero_grad()
loss_with_params(model, theta, x, y).backward()
optimizer.step()
changed_b = max_change(model, before)
w_new, w_model = theta_new["net.0.weight"], model.net[0].weight
print("                              (가) 새 딕셔너리          (나) optimizer.step()")
print(f"   모델 가중치가 바뀐 정도     {changed_a:<24.6f}{changed_b:.6f}")
print("   한 걸음 뒤의 값이 있는 곳   theta_new               model 안 (원래 값을 덮어씀)")
print(f"   그 값의 is_leaf             {w_new.is_leaf!s:<24}{w_model.is_leaf}")
print(f"   그 값의 grad_fn             {type(w_new.grad_fn).__name__:<24}{w_model.grad_fn}")
print(
    f"   두 방법의 출력 차이(최대): {(out_dict - model(x)).abs().max().item():.1e}   ← 계산 결과는 같다"
)
print(
    "   → (나)는 출발점이 사라지고, 새 값이 출발점에서 어떻게 만들어졌는지(grad_fn)도 남지 않는다"
)
print(
    "   → (가)는 출발점이 모델에 그대로 있고, 새 값은 '출발점 - 0.01 × 기울기' 라는 뺄셈(SubBackward0)으로 이어져 있다"
)

import time

import torch
from mat_to_numpy import load_data
from train import build_model, data_loss, equation_loss, random_batch

torch.manual_seed(0)
device = torch.device("cpu")
txy_data, c_data, txy_eqns, fields = load_data()
print()
model = build_model(txy_data, device)
last_v = model.net[
    -1
].parametrizations.weight.original1  # 마지막 층의 가중치 (4, 200): 출력 하나에 한 행


def row_grads(loss):
    model.zero_grad()
    loss.backward()
    return "  ".join(f"{name} {g:.1e}" for name, g in zip("cuvp", last_v.grad.norm(dim=1).tolist()))


print("1) equation_loss(model, txy): 좌표만 있으면 계산된다")
(txy_e,) = random_batch(txy_eqns, batch_size=500)
loss_e = equation_loss(model, txy_e)
print(
    f"   txy_e {tuple(txy_e.shape)}  → 방정식 손실 {loss_e.item():.3e}  ← 숫자 하나 (잔차 4개의 제곱 평균을 더한 값)"
)
print(
    f"   넘겨준 txy_e 의 requires_grad: {txy_e.requires_grad}  ← 함수 안에서 켰다. 입력으로 미분하려면 필요하다"
)
print()

print("2) 관측한 적 없는 곳에서도 된다")
box_min, box_max = txy_data.min(dim=0).values, txy_data.max(dim=0).values
anywhere = box_min + torch.rand(500, 3) * (box_max - box_min)  # 데이터가 놓인 범위 안의 아무 좌표
print(
    f"   아무 좌표 500개 (t {box_min[0].item():.2f}~{box_max[0].item():.2f} 사이 아무 시각) → 방정식 손실 {equation_loss(model, anywhere).item():.3e}"
)
print(
    "   → 데이터 손실은 농도를 잰 시각 11개에서만 계산되지만, 방정식 손실은 그 사이 시각에서도 계산된다"
)
print()

print("3) 두 손실이 마지막 층의 어느 행에 기울기를 보내나")
txy_d, c_d = random_batch(txy_data, c_data, batch_size=500)
print(f"   데이터 손실 : {row_grads(data_loss(model, txy_d, c_d))}")
print(f"   방정식 손실 : {row_grads(equation_loss(model, txy_e))}")
print(
    "   → 방정식 손실은 u, v, p 를 내는 행에도 기울기를 보낸다. 정답 없이 u, v, p 가 배우는 통로가 이것이다"
)
print()

print("4) 방정식 손실만으로는 부족하다: 아무것도 흐르지 않는 상태도 방정식을 만족한다")
flat = build_model(txy_data, device)
with torch.no_grad():
    flat.net[-1].parametrizations.weight.original0.zero_()  # 마지막 층의 가중치 크기를 0 으로
    flat.net[-1].bias.copy_(torch.tensor([0.7, 0.0, 0.0, 0.0]))  # 어디서나 c = 0.7, u = v = p = 0
print(
    f"   어디서나 (c, u, v, p) = (0.7, 0, 0, 0) 을 내는 모델: {[[round(v, 2) for v in row] for row in flat(txy_d[:2]).tolist()]}"
)
print(
    f"   방정식 손실 {equation_loss(flat, txy_e).item():.3e}  ← 0. 모든 미분이 0 이라 식이 전부 0 = 0 이 된다"
)
print(
    f"   데이터 손실 {data_loss(flat, txy_d, c_d).item():.3e}  ← 0 이 아니다. 관측한 농도와 다르다"
)
print(
    "   → 방정식은 '가능한 유동'을 걸러 낼 뿐이고, 그중 어느 것인지는 농도 관측이 정한다. 그래서 두 손실을 더한다"
)
print()

print("5) 계산 비용 (배치 500, 손실 계산 + backward 한 번)")
for label, fn in (
    ("데이터 손실", lambda: data_loss(model, txy_d, c_d)),
    ("방정식 손실", lambda: equation_loss(model, txy_e)),
):
    model.zero_grad()
    start = time.perf_counter()
    fn().backward()
    print(f"   {label}: {time.perf_counter() - start:.2f}초")
print(
    "   → 방정식 손실이 훨씬 무겁다. 1차 미분 4번, 2차 미분 6번을 한 뒤에 그것을 다시 가중치로 미분한다"
)

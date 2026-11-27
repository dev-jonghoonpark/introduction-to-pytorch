import torch
from mat_to_numpy import load_data, snapshot
from train import build_model, data_loss, random_batch
from utils import field_errors

torch.manual_seed(0)
device = torch.device("cpu")
txy_data, c_data, txy_eqns, fields = load_data()
print()
inputs, targets = snapshot(fields, -1)


def show(errors):
    return "  ".join(f"{name} {value:6.3f}" for name, value in errors.items())


print("1) build_model: 입력 정규화 통계를 넣은 PINN")
model = build_model(txy_data, device)
print(f"   model.mean = {[round(v, 3) for v in model.mean.tolist()]}  ← txy_data.mean(dim=0)")
print()

print("2) random_batch: 여러 텐서에서 같은 행을 뽑는다")
txy, c = random_batch(txy_data, c_data, batch_size=4)
print(f"   txy {tuple(txy.shape)}, c {tuple(c.shape)}")
idx = [(txy_data == row).all(dim=1).nonzero()[0, 0].item() for row in txy]
print(f"   뽑힌 행 번호 {idx}")
print(f"   c 가 그 행의 농도와 같은가: {torch.equal(c, c_data[idx])}")
print()

print("3) data_loss: 예측한 c 와 관측한 c 의 평균제곱오차")
txy, c = random_batch(txy_data, c_data, batch_size=2000)
loss = data_loss(model, txy, c)
print(
    f"   model(txy) {tuple(model(txy).shape)} → [:, 0:1] {tuple(model(txy)[:, 0:1].shape)}  ← 첫 열(c)만 쓴다"
)
print(f"   학습 전 손실 {loss.item():.4f}")
print()

print("4) 이 손실의 기울기는 출력 네 개 중 어디로 가나 (마지막 Linear 층의 행별 기울기 크기)")
loss.backward()
last = model.net[-1]
grad_v = last.parametrizations.weight.original1.grad  # (4, 200): 출력 하나에 한 행
for i, name in enumerate("cuvp"):
    tail = "" if grad_v[i].norm() > 0 else "  ← 0. 이 출력을 바꿀 이유가 없다"
    print(f"   {name} 를 내는 행: {grad_v[i].norm().item():.6f}{tail}")
print()

ITERATIONS, BATCH = 300, 2000
print(
    f"5) 데이터 손실만으로 {ITERATIONS}회 학습 (배치 {BATCH}, 한 번에 전체 {len(txy_data):,}행 중 {BATCH}행)"
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
before = field_errors(model, inputs, targets)[0]
print(f"   [  0] 손실    -      마지막 시각 상대 오차  {show(before)}")
for it in range(1, ITERATIONS + 1):
    model.train()
    txy, c = random_batch(txy_data, c_data, batch_size=BATCH)
    loss = data_loss(model, txy, c)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if it % 50 == 0:
        print(
            f"   [{it:3d}] 손실 {loss.item():.4f}  마지막 시각 상대 오차  {show(field_errors(model, inputs, targets)[0])}"
        )
after = field_errors(model, inputs, targets)[0]
print(f"   → c 의 오차는 {before['c']:.2f} 에서 {after['c']:.2f} 로 내려왔다")
print(
    f"   → u {before['u']:.2f} → {after['u']:.2f}, v {before['v']:.2f} → {after['v']:.2f}, p {before['p']:.2f} → {after['p']:.2f}. 셋 다 여전히 1 보다 크다(평균도 못 맞힌다)"
)
print("   → 조금씩 움직인 것은 c 를 맞추느라 앞쪽 층이 바뀐 부산물이다. 맞는 쪽으로 간 것이 아니다")
print(
    "   → c 도 0.8 이면 '평균만 맞히는 수준(1.0)'에서 조금 나아간 정도다. 300회로는 무늬까지 맞히지 못한다"
)

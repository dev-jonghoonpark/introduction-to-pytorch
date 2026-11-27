import time

import torch
from mat_to_numpy import load_data
from train import build_model, train_step

torch.manual_seed(0)
device = torch.device("cpu")
txy_data, c_data, txy_eqns, fields = load_data()
print()
model = build_model(txy_data, device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
last_v = model.net[-1].parametrizations.weight.original1
BATCH = 500  # 완성본의 기본값은 2,000 이다. demo 는 빨리 끝나도록 줄였다

print("1) train_step 한 번: 손실 두 개를 숫자로 돌려준다")
before = last_v.detach().clone()
loss_d, loss_e = train_step(model, optimizer, txy_data, c_data, txy_eqns, BATCH)
print(
    f"   데이터 손실 {loss_d:.4e}, 방정식 손실 {loss_e:.4e}  ({type(loss_d).__name__}, {type(loss_e).__name__})"
)
moved = (last_v.detach() - before).norm(dim=1)
print(
    "   마지막 층에서 출력별 행이 움직인 크기: "
    + "  ".join(f"{n} {m:.4f}" for n, m in zip("cuvp", moved.tolist()))
)
print("   → 네 행이 모두 움직였다. 6단계(데이터 손실만)에서는 c 행만 기울기를 받았다")
print()

print(f"2) 이어서 14번 더 (배치 {BATCH})")
start = time.time()
print(f"   [ 1] 데이터 {loss_d:.4e}  방정식 {loss_e:.4e}  합 {loss_d + loss_e:.4e}")
for it in range(2, 16):
    loss_d, loss_e = train_step(model, optimizer, txy_data, c_data, txy_eqns, BATCH)
    if it % 2 == 1:
        print(f"   [{it:2d}] 데이터 {loss_d:.4e}  방정식 {loss_e:.4e}  합 {loss_d + loss_e:.4e}")
elapsed = time.time() - start
print("   → 데이터 손실이 빠르게 줄고, 방정식 손실은 처음에 오히려 커진다")
print(
    "   → 처음의 모델은 출력이 0 근처로 평평해서 방정식을 '이미' 만족하고 있었다. 농도를 맞추려고 출력이 움직이면서 잔차가 생긴다"
)
print()

print("3) 관측점과 방정식 점은 스텝마다 따로 뽑는다")
print(
    f"   관측 텐서 {tuple(txy_data.shape)} 에서 {BATCH}행, 방정식 텐서 {tuple(txy_eqns.shape)} 에서 {BATCH}행"
)
print(
    f"   15 스텝 동안 본 관측 행은 많아야 {15 * BATCH:,}개로, 전체의 {15 * BATCH / len(txy_data):.1%} 다"
)

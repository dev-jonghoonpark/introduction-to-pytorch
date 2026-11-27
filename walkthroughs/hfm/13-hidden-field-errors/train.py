"""12.2 은닉 유체 메카니즘(HFM, Hidden Fluid Mechanics) - 학습

원기둥 뒤로 흐르는 유동에서 "농도 c 만 관측"하고, 나비에-스토크스 방정식을 손실에 넣어
관측하지 않은 속도 (u, v) 와 압력 p 까지 추정하는 물리 정보 신경망(PINN)을 학습한다.
손실 = 농도 데이터 오차 + 지배 방정식 잔차. u, v, p 의 정답은 학습에 쓰지 않는다.

실행: uv run python ch12_scientific/hfm/train.py
      uv run python ch12_scientific/hfm/train.py --iterations 5000 --resume   (이어서 학습)
"""

# %%
import time

import matplotlib.pyplot as plt
import torch
from mat_to_numpy import snapshot
from utils import PINN, field_errors, navier_stokes_2d

from ptintro import save_fig


# %%
def build_model(txy_data, device, resume_path=None):
    """PINN 을 만든다. 입력 정규화 통계는 학습 데이터에서 구해 모델 안(buffer)에 넣어 둔다."""
    model = PINN(mean=txy_data.mean(dim=0), std=txy_data.std(dim=0)).to(device)
    if resume_path is not None:
        model.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print(f"가중치를 불러왔다: {resume_path}")
    return model


def random_batch(*tensors, batch_size):
    """같은 길이의 텐서들에서 같은 무작위 행을 batch_size 개 뽑는다."""
    idx = torch.randint(len(tensors[0]), (batch_size,), device=tensors[0].device)
    return [t[idx] for t in tensors]


# %%
def data_loss(model, txy, c_true):
    """데이터 손실: 관측한 농도와 예측한 농도(출력의 첫 열)의 평균제곱오차."""
    c_pred = model(txy)[:, 0:1]
    return torch.mean((c_pred - c_true) ** 2)


def equation_loss(model, txy):
    """방정식 손실: 나비에-스토크스 잔차 4개의 제곱 평균을 더한 값. 정답이 필요 없다."""
    txy = txy.requires_grad_(True)  # 출력을 입력으로 미분해야 하므로 입력에 기울기 추적을 켠다
    residuals = navier_stokes_2d(model(txy), txy)
    return sum(torch.mean(e**2) for e in residuals)


def train_step(model, optimizer, txy_data, c_data, txy_eqns, batch_size):
    """학습 한 스텝: 두 손실을 더해 역전파한다."""
    model.train()
    txy_d, c_d = random_batch(txy_data, c_data, batch_size=batch_size)
    (txy_e,) = random_batch(txy_eqns, batch_size=batch_size)

    loss_d = data_loss(model, txy_d, c_d)
    loss_e = equation_loss(model, txy_e)
    loss = loss_d + loss_e

    optimizer.zero_grad()
    loss.backward()  # 입력에 대한 미분(2차까지)을 다시 가중치로 미분한다
    optimizer.step()
    return loss_d.item(), loss_e.item()


# %%
def last_snapshot_errors(model, fields):
    """마지막 시각 스냅숏에서 c, u, v, p 의 상대 오차를 잰다(u, v, p 는 학습에 쓰지 않은 값)."""
    inputs, targets = snapshot(fields, -1)
    errors, _ = field_errors(model, inputs, targets)
    return "  ".join(f"{name}: {value:.3f}" for name, value in errors.items())


def train(model, txy_data, c_data, txy_eqns, iterations, batch_size, lr):
    """학습 루프. 손실 기록 {"data": [...], "eqns": [...]} 을 돌려준다."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"data": [], "eqns": []}
    log_every = max(1, iterations // 10)
    start = time.time()

    for it in range(1, iterations + 1):
        loss_d, loss_e = train_step(model, optimizer, txy_data, c_data, txy_eqns, batch_size)
        history["data"].append(loss_d)
        history["eqns"].append(loss_e)
        if it % log_every == 0 or it == 1:
            print(
                f"[{it:5d}/{iterations}] 손실 {loss_d + loss_e:.3e} "
                f"(데이터 {loss_d:.3e}, 방정식 {loss_e:.3e})  {time.time() - start:.0f}초"
            )
    return history


def plot_history(history):
    plt.figure(figsize=(7, 4))
    plt.semilogy(history["data"], label="data loss (concentration)")
    plt.semilogy(history["eqns"], label="equation loss (Navier-Stokes residual)")
    plt.xlabel("iteration")
    plt.legend()
    save_fig("ch12", "hfm_train_loss")

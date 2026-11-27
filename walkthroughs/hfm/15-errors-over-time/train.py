"""12.2 은닉 유체 메카니즘(HFM, Hidden Fluid Mechanics) - 학습

원기둥 뒤로 흐르는 유동에서 "농도 c 만 관측"하고, 나비에-스토크스 방정식을 손실에 넣어
관측하지 않은 속도 (u, v) 와 압력 p 까지 추정하는 물리 정보 신경망(PINN)을 학습한다.
손실 = 농도 데이터 오차 + 지배 방정식 잔차. u, v, p 의 정답은 학습에 쓰지 않는다.

실행: uv run python ch12_scientific/hfm/train.py
      uv run python ch12_scientific/hfm/train.py --iterations 5000 --resume   (이어서 학습)
"""

# %%
import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from mat_to_numpy import DATA_PATH, load_data, snapshot
from utils import MODEL_PATH, PINN, field_errors, navier_stokes_2d

from ptintro import QUICK, get_device, save_fig, set_seed


# %%
def parse_args():
    # 교재는 GPU에서 배치 10,000으로 수십 시간(--total_time 40) 학습한다.
    # 여기서는 노트북에서 몇 분 안에 끝나도록 반복 수와 배치를 줄였다. 이 정도로는 농도의
    # 평균 수준만 맞고 속도·압력은 아직 맞지 않는다. 제대로 보려면 --iterations 와
    # --batch_size 를 키워 --resume 으로 이어서 학습한다.
    parser = argparse.ArgumentParser(description="Hidden Fluid Mechanics - 학습")
    parser.add_argument("--datapath", default=str(DATA_PATH), help="데이터(.mat) 경로")
    parser.add_argument("--modelpath", default=str(MODEL_PATH), help="가중치 저장 경로")
    parser.add_argument("--resume", action="store_true", help="저장된 가중치에서 이어서 학습")
    parser.add_argument("--num_samples", default=100_000, type=int, help="사용할 공간 점 수")
    parser.add_argument("--batch_size", default=500 if QUICK else 2_000, type=int)
    parser.add_argument("--iterations", default=20 if QUICK else 300, type=int)
    parser.add_argument("--lr", default=1e-3, type=float, help="교재는 1e-4 (긴 학습 기준)")
    args, _ = parser.parse_known_args()  # 셀 단위 실행(ipykernel)에서도 동작하도록
    return args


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


# %%
def main():
    args = parse_args()
    print(args)
    set_seed(0)
    device = get_device()
    print(f"장치: {device}")

    # 데이터: 농도 관측 지점(txy_data, c_data)과 방정식을 적용할 지점(txy_eqns)
    txy_data, c_data, txy_eqns, fields = load_data(args.datapath, args.num_samples)
    txy_data, c_data, txy_eqns = txy_data.to(device), c_data.to(device), txy_eqns.to(device)

    model = build_model(txy_data, device, args.modelpath if args.resume else None)
    print(f"학습 전 상대 오차  {last_snapshot_errors(model, fields)}")

    history = train(model, txy_data, c_data, txy_eqns, args.iterations, args.batch_size, args.lr)

    Path(args.modelpath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.modelpath)
    print(f"가중치 저장: {args.modelpath}")
    print(f"학습 후 상대 오차  {last_snapshot_errors(model, fields)}")
    plot_history(history)


if __name__ == "__main__":
    main()

"""12.2 은닉 유체 메카니즘(HFM) - 평가

train.py 가 저장한 가중치를 불러와 모든 시각에서 c, u, v, p 의 상대 오차를 재고,
마지막 시각의 정답과 예측을 나란히 그린다. u, v, p 는 학습 때 한 번도 보여 주지 않은 값이다.

실행: uv run python ch12_scientific/hfm/evaluation.py   (먼저 train.py 를 실행해 둔다)
"""

# %%
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from mat_to_numpy import DATA_PATH, load_mat, snapshot
from utils import MODEL_PATH, PINN, field_errors

from ptintro import get_device, save_fig

FIELD_NAMES = "cuvp"  # 모델 출력의 열 순서


# %%
def parse_args():
    parser = argparse.ArgumentParser(description="Hidden Fluid Mechanics - 평가")
    parser.add_argument("--datapath", default=str(DATA_PATH), help="데이터(.mat) 경로")
    parser.add_argument("--modelpath", default=str(MODEL_PATH), help="학습된 가중치 경로")
    args, _ = parser.parse_known_args()
    return args


def load_model(path, device):
    """저장된 가중치로 PINN 을 복원한다.

    입력 정규화 통계(mean, std)도 가중치 파일에 들어 있어서 학습 데이터를 다시 볼 필요가 없다.
    """
    if not Path(path).exists():
        raise SystemExit(
            f"가중치 파일이 없습니다: {path}\n"
            "먼저 `uv run python ch12_scientific/hfm/train.py` 로 학습하세요."
        )
    model = PINN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


# %%
def errors_over_time(model, fields):
    """모든 시각 스냅숏에서 상대 오차를 잰다. {물리량: [시각별 오차]} 를 돌려준다."""
    times = fields["T"][0]
    history = {name: [] for name in FIELD_NAMES}
    for index, t in enumerate(times):
        inputs, targets = snapshot(fields, index)
        errors, _ = field_errors(model, inputs, targets)
        for name, value in errors.items():
            history[name].append(value)
        line = "  ".join(f"{name}: {value:.3f}" for name, value in errors.items())
        print(f"[t = {t:5.2f}] 상대 오차  {line}")
    print("평균 상대 오차  " + "  ".join(f"{k}: {sum(v) / len(v):.3f}" for k, v in history.items()))
    return history


def plot_error_graph(times, history):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
    fig.suptitle("Relative L2 error")
    for ax, name in zip(axes.flat, FIELD_NAMES):
        ax.plot(times, history[name], "o-")
        ax.set_title(f"{name}(t, x, y)")
    for ax in axes[1]:
        ax.set_xlabel("time")
    save_fig("ch12", "hfm_error_graph")


# %%
def plot_snapshot(model, fields, index=-1, max_points=30_000):
    """한 시각의 정답(reference)과 예측(prediction)을 물리량별로 나란히 그린다."""
    inputs, targets = snapshot(fields, index)
    _, pred = field_errors(model, inputs, targets)
    keep = torch.randperm(len(inputs))[:max_points]  # 산점도가 너무 무겁지 않게 일부만 그린다
    x, y = inputs[keep, 1].numpy(), inputs[keep, 2].numpy()

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for i, name in enumerate("cpuv"):
        column = FIELD_NAMES.index(name)
        truth, guess = targets[keep, column].numpy(), pred[keep, column].numpy()
        row, col = divmod(i, 2)
        for ax, values, kind in (
            (axes[row, 2 * col], truth, "reference"),
            (axes[row, 2 * col + 1], guess, "prediction"),
        ):
            sc = ax.scatter(x, y, c=values, cmap="jet", s=2, vmin=truth.min(), vmax=truth.max())
            ax.set_title(f"{name} {kind}", fontsize=18)
            ax.set_aspect("equal")
            fig.colorbar(sc, ax=ax, shrink=0.7)
    fig.suptitle(f"t = {fields['T'][0, index]:.2f}", fontsize=18)
    save_fig("ch12", "hfm_last_time_prediction")


# %%
def main():
    args = parse_args()
    device = get_device()
    print(f"장치: {device}")

    model = load_model(args.modelpath, device)
    fields = load_mat(args.datapath)

    history = errors_over_time(model, fields)
    plot_error_graph(fields["T"][0], history)
    plot_snapshot(model, fields, index=-1)


if __name__ == "__main__":
    main()

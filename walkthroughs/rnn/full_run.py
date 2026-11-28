"""demo 한 번(1분)에 넣기에는 오래 걸리는 실험 두 가지를 미리 돌려 결과를 JSON 으로 저장한다.

    PTINTRO_DEVICE=cpu uv run python walkthroughs/rnn/full_run.py

1. KOSPI: 완성본의 RNN / LSTM / GRU 를 시드 10개로 각각 300 에폭 학습해 학습·테스트 RMSE 를 모은다.
   → full_run_kospi.json  (10, 13, 14단계 demo 가 읽는다)
2. 기억 과제: 첫 시점의 값을 마지막 시점에 답하는 합성 과제를 길이 10 / 30 / 60 으로 학습한다.
   → full_run_memory.json (11, 13, 14단계 demo 가 읽는다)
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "14-gru-and-comparison"))  # 마지막 단계의 코드 = 완성본

import gru
import lstm
import rnn
from _common import evaluate, load_kospi, train

from ptintro import set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
DEVICE = torch.device("cpu")
SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_rmse_by_range(result, data) -> dict:
    """테스트 정답이 학습 때 본 범위의 안 / 아래 / 위에 있는 날로 나눠 RMSE 를 구한다."""
    truth, guess = result["테스트_정답"], result["테스트"]
    lo, hi = data.y_scaler.data_min_[0], data.y_scaler.data_max_[0]
    masks = {"inside": (truth >= lo) & (truth <= hi), "below": truth < lo, "above": truth > hi}
    return {f"test_rmse_{k}": rmse(guess[m], truth[m]) for k, m in masks.items()}


# ── 1. KOSPI: 시드를 바꿔 가며 세 모델 학습 ───────────────────────────────────
def run_kospi() -> dict:
    models = {"RNN": (rnn, rnn.VanillaRNN), "LSTM": (lstm, lstm.LSTM), "GRU": (gru, gru.GRU)}
    rows = []
    for name, (module, cls) in models.items():
        for seed in SEEDS:
            # 각 파일의 main() 과 같은 순서: 시드 → 데이터 → 모델 → 학습 → 평가
            set_seed(seed)
            data = load_kospi(module.SEQUENCE_LENGTH, module.N_TRAIN)
            model = cls(
                data.input_size, module.HIDDEN_SIZE, module.NUM_LAYERS, module.SEQUENCE_LENGTH
            )
            start = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                losses = train(model, data, DEVICE, num_epochs=module.NUM_EPOCHS)
                result = evaluate(model, data, DEVICE)
            row = {
                "model": name,
                "seed": seed,
                "final_loss": losses[-1],
                "train_rmse": rmse(result["학습"], result["학습_정답"]),
                "test_rmse": rmse(result["테스트"], result["테스트_정답"]),
                **test_rmse_by_range(result, data),
                "seconds": time.time() - start,
            }
            rows.append(row)
            print(
                f"{name:<4} 시드 {seed:2d}  학습 RMSE {row['train_rmse']:5.1f}  "
                f"테스트 RMSE {row['test_rmse']:5.1f}  ({row['seconds']:.1f}초)",
                flush=True,
            )
    return {"seeds": SEEDS, "epochs": rnn.NUM_EPOCHS, "rows": rows}


# ── 2. 기억 과제: 첫 값을 끝까지 들고 가기 ────────────────────────────────────
MEMORY_LENGTHS = [10, 30, 60]
MEMORY_SEEDS = [0, 1, 2, 3, 4]
MEMORY_STEPS = 1500
MEMORY_HIDDEN = 16
FORGET_BIAS = 3.0  # sigmoid(3) = 0.95: 망각 게이트를 거의 열어 둔 채로 시작한다


class LastStepModel(nn.Module):
    """순환층을 끝까지 돌린 뒤 **마지막 시점의 은닉 상태만** 보고 값 1개를 낸다.

    완성본처럼 모든 시점을 이어 붙이면 출력층이 첫 시점을 직접 볼 수 있어서,
    순환을 따라 정보를 옮기는 능력을 잴 수 없다.
    """

    def __init__(self, kind: str):
        super().__init__()
        cell = {"RNN": nn.RNN, "LSTM": nn.LSTM, "LSTM+forget": nn.LSTM, "GRU": nn.GRU}[kind]
        self.recurrent = cell(1, MEMORY_HIDDEN, batch_first=True)
        if kind == "LSTM+forget":
            # nn.LSTM 의 편향은 [입력, 망각, 후보, 출력] 게이트 순서로 이어져 있다
            with torch.no_grad():
                self.recurrent.bias_ih_l0[MEMORY_HIDDEN : 2 * MEMORY_HIDDEN].fill_(FORGET_BIAS)
                self.recurrent.bias_hh_l0[MEMORY_HIDDEN : 2 * MEMORY_HIDDEN].zero_()
        self.fc = nn.Linear(MEMORY_HIDDEN, 1)

    def forward(self, x):
        out, _ = self.recurrent(x)
        return self.fc(out[:, -1])


def memory_batch(n: int, length: int, generator: torch.Generator):
    """입력 [n, length, 1]: 첫 시점만 표준 정규 분포의 값이고 나머지는 0. 정답은 그 첫 값."""
    x = torch.zeros(n, length, 1)
    x[:, 0] = torch.randn(n, 1, generator=generator)
    return x, x[:, 0].clone()


def train_memory(kind: str, length: int, seed: int) -> float:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1000 + seed)
    model = LastStepModel(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(MEMORY_STEPS):
        x, y = memory_batch(64, length, generator)
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x, y = memory_batch(2000, length, generator)
    with torch.no_grad():
        return nn.functional.mse_loss(model(x), y).item()  # 0만 찍으면 약 1.0


def run_memory() -> dict:
    rows = []
    for length in MEMORY_LENGTHS:
        for kind in ("RNN", "LSTM", "LSTM+forget", "GRU"):
            start = time.time()
            mses = [train_memory(kind, length, seed) for seed in MEMORY_SEEDS]
            rows.append({"length": length, "model": kind, "test_mse": mses})
            print(
                f"길이 {length:2d}  {kind:<11}  테스트 MSE "
                + " ".join(f"{m:.3f}" for m in mses)
                + f"  ({time.time() - start:.0f}초)",
                flush=True,
            )
    return {
        "lengths": MEMORY_LENGTHS,
        "seeds": MEMORY_SEEDS,
        "steps": MEMORY_STEPS,
        "hidden": MEMORY_HIDDEN,
        "forget_bias": FORGET_BIAS,
        "rows": rows,
    }


if __name__ == "__main__":
    (HERE / "full_run_kospi.json").write_text(json.dumps(run_kospi(), indent=1))
    (HERE / "full_run_memory.json").write_text(json.dumps(run_memory(), indent=1))

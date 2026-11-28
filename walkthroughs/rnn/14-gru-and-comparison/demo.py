import contextlib
import difflib
import inspect
import io
import json
import os
import unicodedata
from pathlib import Path

import gru
import lstm
import matplotlib.pyplot as plt
import numpy as np
import rnn
import torch
from _common import evaluate, load_kospi, read_kospi, train

from ptintro import set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
SERIES_DIR = Path(__file__).resolve().parent.parent
device = torch.device("cpu")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def pad(text, width):
    """한글은 화면에서 두 칸을 차지하므로 그만큼 빼고 공백을 채운다."""
    wide = sum(unicodedata.east_asian_width(ch) in "WF" for ch in text)
    return text + " " * max(0, width - len(text) - wide)


def code_lines(obj):
    """주석과 docstring 을 뺀 코드 줄만 꺼낸다."""
    lines = []
    for line in inspect.getsource(obj).splitlines():
        code = line.split("  #")[0].rstrip()
        if code.strip() and not code.strip().startswith(("#", '"""')):
            lines.append(code)
    return lines


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


print("1) rnn.py 의 VanillaRNN 과 gru.py 의 GRU 에서 다른 줄 (주석은 빼고 비교)")
for line in difflib.ndiff(code_lines(rnn.VanillaRNN), code_lines(gru.GRU)):
    if line.startswith(("- ", "+ ")):
        print(f"   {line[0]} {line[2:].strip()}")
print(
    "   → 클래스 이름과 층의 종류만 다르다. GRU 는 셀 상태가 없어서 h0 하나만 넘기고 hn 하나만 받는다"
)
print()

print("2) 세 층의 모양과 파라미터 수 (입력 4, 은닉 8, 2층)")
data = load_kospi()
x = data.x_train[:3]
models = {"RNN": (rnn, rnn.VanillaRNN), "LSTM": (lstm, lstm.LSTM), "GRU": (gru, gru.GRU)}
print("   모델   순환층이 돌려주는 것                                  파라미터 수")
for name, (module, cls) in models.items():
    model = cls(data.input_size, module.HIDDEN_SIZE, module.NUM_LAYERS, module.SEQUENCE_LENGTH)
    layer = next(model.children())  # self.rnn / self.lstm / self.gru
    with torch.no_grad():
        out, state = layer(x)
    if isinstance(state, tuple):
        shapes = f"out {tuple(out.shape)}, (hn {tuple(state[0].shape)}, cn {tuple(state[1].shape)})"
    else:
        shapes = f"out {tuple(out.shape)}, hn {tuple(state.shape)}"
    n_layer = sum(p.numel() for p in layer.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"   {name:<5}  {shapes:<52}  {n_all:5d}  = {n_layer // 256} × 256 + 41")
print(
    "   → 식의 벌 수가 RNN 1, GRU 3, LSTM 4 다. GRU 는 게이트 둘(리셋, 업데이트)과 후보 하나를 계산한다"
)
print()

print("3) gru.main() 실행: 완성본 그대로 300 에폭 (두 점선 사이가 main() 이 찍은 것)")
print("-" * 60)
gru.main()
print("-" * 60)
print()

print("4) 같은 시드(42)로 학습한 세 모델의 테스트 구간 예측을 한 그림에")
results = {}
for name, (module, cls) in models.items():
    set_seed(42)
    data = load_kospi(module.SEQUENCE_LENGTH, module.N_TRAIN)
    model = cls(data.input_size, module.HIDDEN_SIZE, module.NUM_LAYERS, module.SEQUENCE_LENGTH)
    with contextlib.redirect_stdout(io.StringIO()):
        train(model, data, device, num_epochs=module.NUM_EPOCHS)
        results[name] = evaluate(model, data, device)
truth = results["RNN"]["테스트_정답"]
lo, hi = data.y_scaler.data_min_[0], data.y_scaler.data_max_[0]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(truth, "k--", linewidth=1.2, label="actual")
for name, color in (("RNN", "tab:blue"), ("LSTM", "tab:red"), ("GRU", "tab:green")):
    ax.plot(results[name]["테스트"], color=color, linewidth=0.9, label=name)
ax.axhspan(lo, hi, color="gray", alpha=0.12, label="range seen in training")
ax.set_xlabel("trading day in the test period")
ax.set_ylabel("KOSPI close")
ax.set_title("test period, seed 42")
ax.legend(fontsize=8)
fig.savefig(image_dir / "three-models.png", dpi=100, bbox_inches="tight")
print("[[image:three-models]]")
print("   모델   학습 RMSE   테스트 RMSE")
for name, result in results.items():
    print(
        f"   {name:<5}    {rmse(result['학습'], result['학습_정답']):5.1f}       {rmse(result['테스트'], truth):5.1f}"
    )
print("   → 회색 띠(학습 때 본 범위) 안에서는 세 선이 실제와 함께 움직인다")
print(
    "   → 띠 아래로 급락한 구간에서 LSTM(빨강)이 가장 덜 내려간다. 띠 위에서는 셋 다 실제에 못 미친다"
)
print()

print("5) 시드 10개로 다시: 완성본 설정 그대로 모델마다 10번씩 학습 (미리 돌려 저장해 둔 결과)")
kospi = json.loads((SERIES_DIR / "full_run_kospi.json").read_text())
seeds = kospi["seeds"]
print(f"   시드 {seeds}, 각 {kospi['epochs']} 에폭. 값은 테스트 RMSE(포인트)")
print("   모델  " + "".join(f"{s:>6d}" for s in seeds) + "    평균  표준편차   최소   최대")
table = {}
for name in models:
    rows = [r for r in kospi["rows"] if r["model"] == name]
    table[name] = rows
    v = np.array([r["test_rmse"] for r in rows])
    print(
        f"   {name:<5} "
        + "".join(f"{t:6.1f}" for t in v)
        + f"   {v.mean():5.1f}   {v.std(ddof=1):5.1f}   {v.min():5.1f}  {v.max():5.1f}"
    )
close = read_kospi()[1][:, 0]
naive = rmse(close[204:-1], close[205:])
print(f"   (기준) 어제 종가 그대로: {naive:.1f}")
means = {name: np.mean([r["test_rmse"] for r in rows]) for name, rows in table.items()}
order = sorted(means, key=means.get)
print(
    f"   → 테스트 RMSE 평균은 {order[0]} {means[order[0]]:.1f} < {order[1]} {means[order[1]]:.1f} < {order[2]} {means[order[2]]:.1f} 순이다"
)
lstm_min = min(r["test_rmse"] for r in table["LSTM"])
others_max = max(r["test_rmse"] for n in ("RNN", "GRU") for r in table[n])
print(
    f"   → LSTM 의 가장 좋은 시드({lstm_min:.1f})가 RNN·GRU 의 가장 나쁜 시드({others_max:.1f})보다 나쁘다. 시드 탓이 아니다"
)
rnn_v = np.array([r["test_rmse"] for r in table["RNN"]])
gru_v = np.array([r["test_rmse"] for r in table["GRU"]])
print(
    f"   → RNN 과 GRU 는 평균 차이가 {abs(rnn_v.mean() - gru_v.mean()):.1f} 이고 표준편차가 {rnn_v.std(ddof=1):.1f}, {gru_v.std(ddof=1):.1f} 이다. "
    f"같은 시드끼리 견주면 10번 가운데 {int((gru_v < rnn_v).sum())}번은 GRU 가 낫다"
)
print("   → 세 모델 모두 어떤 시드에서도 '어제 종가 그대로'보다 낫지 않다")

fig, ax = plt.subplots(figsize=(7, 3.6))
for k, (name, color) in enumerate((("RNN", "tab:blue"), ("LSTM", "tab:red"), ("GRU", "tab:green"))):
    v = [r["test_rmse"] for r in table[name]]
    ax.scatter([k] * len(v), v, color=color, alpha=0.7)
    ax.hlines(np.mean(v), k - 0.25, k + 0.25, color=color)
ax.axhline(naive, color="gray", linestyle=":", label="yesterday's close as the prediction")
ax.set_xticks(range(3), ["RNN", "LSTM", "GRU"])
ax.set_ylabel("test RMSE (points)")
ax.set_title("10 seeds per model (bar = mean)")
ax.legend(fontsize=8)
fig.savefig(image_dir / "seeds.png", dpi=100, bbox_inches="tight")
print("[[image:seeds]]")
print()

print(
    "6) 차이는 어디서 나오나: 테스트 정답이 학습 때 본 범위의 안 / 아래 / 위에 있는 날로 나눈 RMSE (시드 10개 평균)"
)
print("   모델   학습 구간   테스트 전체   범위 안(128일)   범위 아래(31일)   범위 위(67일)")
for name, rows in table.items():
    avg = {k: np.mean([r[k] for r in rows]) for k in rows[0] if k.endswith("rmse") or "rmse_" in k}
    print(
        f"   {name:<5}    {avg['train_rmse']:5.1f}       {avg['test_rmse']:5.1f}          {avg['test_rmse_inside']:5.1f}"
        f"            {avg['test_rmse_below']:5.1f}           {avg['test_rmse_above']:5.1f}"
    )
print("   → 학습 구간과 '범위 안'에서는 세 모델이 몇 포인트 안에서 같다")
print(
    "   → 차이는 '범위 아래', 곧 학습 때 본 적 없는 급락 구간에서 난다. 과거를 기억하는 능력과는 상관없는 곳이다"
)
print()

print("7) 기억 과제 전체 표 (미리 돌려 저장해 둔 결과)")
memory = json.loads((SERIES_DIR / "full_run_memory.json").read_text())
labels = {
    "RNN": "nn.RNN",
    "LSTM": "nn.LSTM (기본 초기화)",
    "LSTM+forget": f"nn.LSTM (망각 편향 {memory['forget_bias']:.0f})",
    "GRU": "nn.GRU",
}
print(
    f"   첫 시점의 값을 마지막 시점에 답하기. {memory['steps']:,}번 갱신. "
    f"시드 {len(memory['seeds'])}개 가운데 테스트 MSE 가 0.05 아래로 내려간 수"
)
print(f"   {pad('층', 26)}" + "".join(pad(f"길이 {n}", 11) for n in memory["lengths"]))
for kind, label in labels.items():
    cells = []
    for length in memory["lengths"]:
        mses = next(
            r["test_mse"] for r in memory["rows"] if r["model"] == kind and r["length"] == length
        )
        cells.append(f"{sum(m < 0.05 for m in mses)} / {len(mses)}")
    print(f"   {pad(label, 26)}" + "".join(f"{c:<11}" for c in cells))
print("   → 과거를 오래 들고 가야 하는 과제에서는 순서가 다르다")
print(
    "   → KOSPI 에서 가장 나빴던 LSTM 이, 망각 게이트를 열어 두면 길이 60 을 푸는 유일한 모델이다"
)
print(
    "   → 기본 초기화 그대로의 nn.LSTM 은 길이 30 에서 RNN 보다도 못하다. GRU 는 손대지 않고도 길이 30 까지 푼다"
)
print("   → 이 표는 1,500번 갱신했을 때의 결과다. 더 오래 학습하면 달라질 수 있다")

import difflib
import inspect
import json
import os
import shutil
import unicodedata
from pathlib import Path

import lstm
import rnn
import torch
from _common import load_kospi

from ptintro import OUTPUT_DIR

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
torch.manual_seed(0)
SERIES_DIR = Path(__file__).resolve().parent.parent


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


print("1) rnn.py 의 VanillaRNN 과 lstm.py 의 LSTM 에서 다른 줄 (주석은 빼고 비교)")
a, b = code_lines(rnn.VanillaRNN), code_lines(lstm.LSTM)
for line in difflib.ndiff(a, b):
    if line.startswith(("- ", "+ ")):
        print(f"   {line[0]} {line[2:].strip()}")
same = sum(1 for line in difflib.ndiff(a, b) if line.startswith("  "))
print(
    f"   → 코드 {len(b)}줄 가운데 {same}줄이 같다. 층의 종류, 셀 상태 c0 를 만드는 줄, 그것을 넘기고 받는 줄만 다르다"
)
print()

data = load_kospi()
x = data.x_train[:3]
model = lstm.LSTM(data.input_size, lstm.HIDDEN_SIZE, lstm.NUM_LAYERS, lstm.SEQUENCE_LENGTH)

print("2) forward 안에서 오가는 텐서의 모양 (2층)")
h0 = torch.zeros(2, 3, 8)
c0 = torch.zeros(2, 3, 8)
with torch.no_grad():
    out, (hn, cn) = model.lstm(x, (h0, c0))
    y_hat = model(x)
print(
    f"   넣는 것: x {tuple(x.shape)}, (h0 {tuple(h0.shape)}, c0 {tuple(c0.shape)})  ← 상태 두 개를 튜플로"
)
print(f"   받는 것: out {tuple(out.shape)}, (hn {tuple(hn.shape)}, cn {tuple(cn.shape)})")
print(f"   model(x): {tuple(x.shape)} → {tuple(y_hat.shape)}  ← 바깥에서 보면 VanillaRNN 과 같다")
try:
    model.lstm(x, h0)  # RNN 처럼 h0 하나만 넘기면
except Exception as e:  # noqa: BLE001
    print(f"   h0 하나만 넘기면 오류: {type(e).__name__}: {str(e).splitlines()[0][:70]}")
print()

print("3) 파라미터 수")
n_rnn = sum(p.numel() for p in rnn.VanillaRNN(4, 8, 2, 5).parameters())
n_lstm = sum(p.numel() for p in model.parameters())
print(f"   VanillaRNN: {n_rnn}  = 256 + 41")
print(f"   LSTM      : {n_lstm}  = 4 × 256 + 41")
print()

print("4) lstm.main() 실행: 완성본 그대로 300 에폭 (두 점선 사이가 main() 이 찍은 것)")
print("-" * 60)
lstm.main()
print("-" * 60)
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_DIR / "ch07" / "02_lstm_prediction.png", image_dir / "prediction.png")
print("[[image:prediction]]")
kospi = json.loads((SERIES_DIR / "full_run_kospi.json").read_text())
rnn_42 = next(r for r in kospi["rows"] if r["model"] == "RNN" and r["seed"] == 42)
lstm_42 = next(r for r in kospi["rows"] if r["model"] == "LSTM" and r["seed"] == 42)
print("   같은 시드(42)의 결과        학습 RMSE   테스트 RMSE")
print(
    f"     VanillaRNN (10단계)        {rnn_42['train_rmse']:5.1f}       {rnn_42['test_rmse']:5.1f}"
)
print(
    f"     LSTM                       {lstm_42['train_rmse']:5.1f}       {lstm_42['test_rmse']:5.1f}"
)
print("   → LSTM 으로 바꿨는데 테스트 RMSE 가 더 크다. 학습 구간의 오차도 조금 더 크다")
print(
    "   → 시드 하나의 결과다. 10단계에서 본 대로 시드에 따라 흔들리므로, 14단계에서 시드 10개로 다시 비교한다"
)
print()

print("5) 11단계의 기억 과제를 LSTM 으로 (미리 돌려 저장해 둔 결과)")
memory = json.loads((SERIES_DIR / "full_run_memory.json").read_text())
labels = {
    "RNN": "nn.RNN",
    "LSTM": "nn.LSTM (기본 초기화)",
    "LSTM+forget": f"nn.LSTM (망각 편향 {memory['forget_bias']:.0f})",
}
print(
    f"   첫 시점의 값을 마지막 시점에 답하기. {memory['steps']:,}번 갱신, 시드 {len(memory['seeds'])}개. "
    "값은 테스트 MSE (0 만 찍으면 약 1.0)"
)
print(f"   길이   {pad('층', 24)}{pad('시드별 테스트 MSE', 37)}0.05 아래")
for row in memory["rows"]:
    if row["model"] in labels:
        mses = row["test_mse"]
        solved = sum(m < 0.05 for m in mses)
        print(
            f"   {row['length']:4d}   {pad(labels[row['model']], 24)}"
            + "  ".join(f"{m:.3f}" for m in mses)
            + f"      {solved} / {len(mses)}"
        )
print("   → 기본 초기화의 nn.LSTM 은 길이 30 에서 한 시드도 풀지 못한다. RNN(2 / 5)보다도 못하다")
print("   → 망각 게이트를 열어 두고 시작하면(편향 3) 길이 60 까지 모든 시드가 푼다")
print(
    "   → 12단계에서 잰 기울기와 같은 순서다. 게이트가 0.5 에서 시작하면 셀 상태도 한 칸마다 절반씩 사라진다"
)

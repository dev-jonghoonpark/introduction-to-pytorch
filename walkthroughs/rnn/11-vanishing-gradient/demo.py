import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from _common import load_kospi, train
from rnn import HIDDEN_SIZE, NUM_EPOCHS, NUM_LAYERS, SEQUENCE_LENGTH, VanillaRNN
from torch import nn

from ptintro import set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다


def input_gradients(layer, length):
    """마지막 시점의 은닉 상태를 각 시점의 입력으로 미분한 기울기의 크기. 길이 length 의 벡터."""
    torch.manual_seed(0)
    x = torch.randn(32, length, 4, requires_grad=True)  # 샘플 32개
    out, _ = layer(x)
    out[:, -1].sum().backward()  # 마지막 시점의 은닉 상태만 본다
    return x.grad.norm(dim=(0, 2))  # 시점마다 하나


print("1) 재는 방법: 마지막 시점의 은닉 상태가 각 시점의 입력에 얼마나 민감한가")
torch.manual_seed(0)
layer = nn.RNN(4, 8, batch_first=True)  # 1층, 학습 전
g = input_gradients(layer, 5)
print("   nn.RNN(4, 8), 길이 5. 시점별 기울기의 크기:")
for t, v in enumerate(g.tolist(), start=1):
    print(f"     {t}일째 입력: {v:8.4f}  {'█' * max(1, round(v / g[-1].item() * 40))}")
print(
    f"   → 마지막 날의 입력은 {g[-1]:.2f}, 첫날의 입력은 {g[0]:.2f}. 4일 전으로 가면 {g[0] / g[-1]:.3f}배로 준다"
)
print("   → 기울기가 작다는 것은 '그 입력을 바꿔도 출력이 거의 안 바뀐다'는 뜻이고,")
print("     학습 때는 '그 입력에서 배울 신호가 거의 안 온다'는 뜻이다")
print()

print("2) 길이를 늘리면")
print("   길이   마지막 시점 입력   첫 시점 입력    첫 시점 / 마지막 시점   한 칸마다 평균")
profiles = {}
for length in (5, 10, 20, 50, 100):
    g = input_gradients(layer, length)
    profiles[length] = g
    ratio = (g[0] / g[-1]).item()
    per_step = ratio ** (1 / (length - 1)) if ratio > 0 else float("nan")
    per_step_text = f"{per_step:.2f}배" if ratio > 0 else "(0이라 잴 수 없다)"
    print(
        f"   {length:4d}      {g[-1]:8.4f}        {g[0]:10.3e}        {ratio:10.3e}        {per_step_text}"
    )
print("   → 한 칸 거슬러 갈 때마다 절반 아래로 준다. 20칸이면 100만분의 1, 50칸이면 0이나 다름없다")
print("   → 길이 100 에서는 float32 로 표현할 수 있는 가장 작은 수보다 작아져 정확히 0 이 됐다")
print()

print("3) 왜 줄어드나: 한 칸 거슬러 갈 때 곱해지는 것")
torch.manual_seed(0)
x = torch.randn(1, 20, 4)
with torch.no_grad():
    out, _ = layer(x)
U = layer.weight_hh_l0.detach()
print("   h_t = tanh(W x_t + U h_(t-1) + b) 를 h_(t-1) 로 미분하면  diag(1 - h_t²) · U")
factors = []
for t in (1, 5, 10, 19):
    h_t = out[0, t]
    jacobian = torch.diag(1 - h_t**2) @ U  # [8, 8]
    factors.append(torch.linalg.matrix_norm(jacobian, ord=2).item())
    print(
        f"     t={t + 1:2d}:  1 - h²의 평균 {(1 - h_t**2).mean():.2f},  이 행렬이 벡터를 늘릴 수 있는 최대 배율 {factors[-1]:.2f}"
    )
print(f"   U 만의 최대 배율: {torch.linalg.matrix_norm(U, ord=2):.2f}")
print("   → 1 - h² 는 tanh 의 기울기다. 항상 1 이하이고, h 가 ±1 에 가까울수록 0 에 가깝다")
print("   → 이 행렬을 시점 수만큼 거듭 곱한다. 최대로 잡아도 1보다 작으니 곱할수록 0 으로 간다")
print(
    "     (위의 표에서 실제로 잰 값은 한 칸에 0.4~0.5배였다. 최대 배율은 가장 덜 줄어드는 방향의 값이다)"
)
print()

print("4) 시점별 기울기를 그림으로 (세로축은 로그 눈금)")
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for length, width in ((50, 1.0), (20, 2.5), (5, 4.5)):
    g = profiles[length]
    ax.plot(range(-length + 1, 1), g.tolist(), linewidth=width, label=f"length {length}")
ax.set_yscale("log")
ax.set_xlabel("time step (0 = last)")
ax.set_ylabel("gradient norm w.r.t. input")
ax.set_title("nn.RNN: gradient of the last hidden state")
ax.legend()
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(image_dir / "gradient.png", dpi=100, bbox_inches="tight")
print("[[image:gradient]]")
print("   → 세 선이 겹친다. 길이와 상관없이 '마지막에서 몇 칸 앞인가'만으로 기울기가 정해진다")
print("   → 로그 눈금에서 직선이다. 한 칸마다 같은 비율로 곱해진다는 뜻이다")
print()

print("5) 실제로 못 배우나: 첫 시점의 값을 마지막 시점에 답하는 과제 (미리 돌려 저장해 둔 결과)")
memory = json.loads((Path(__file__).resolve().parent.parent / "full_run_memory.json").read_text())
print(
    "   입력은 첫 시점에만 값이 있고 나머지는 0 이다. 마지막 시점의 은닉 상태만 보고 그 첫 값을 맞힌다"
)
print(
    f"   nn.RNN(1, {memory['hidden']}) + nn.Linear, {memory['steps']:,}번 갱신, 시드 {len(memory['seeds'])}개. "
    "값은 테스트 MSE 다 (0 만 찍으면 약 1.0)"
)
print("   길이    시드별 테스트 MSE                    0.05 아래로 내려간 시드")
for row in memory["rows"]:
    if row["model"] == "RNN":
        mses = row["test_mse"]
        solved = sum(m < 0.05 for m in mses)
        print(
            f"   {row['length']:4d}    "
            + "  ".join(f"{m:.3f}" for m in mses)
            + f"        {solved} / {len(mses)}"
        )
print(
    "   → 길이 10 에서는 모든 시드가 푼다. 길어지면 같은 모델, 같은 과제인데 시드에 따라 풀기도 못 풀기도 한다"
)
print("   → MSE 가 1.0 근처인 시드는 첫 값을 전혀 쓰지 못하고 0 을 찍는 것과 같다")
print()

print("6) 그러면 KOSPI 모델은? 학습한 완성본에서 같은 것을 잰다")
set_seed(42)
data = load_kospi(SEQUENCE_LENGTH)
model = VanillaRNN(data.input_size, HIDDEN_SIZE, NUM_LAYERS, SEQUENCE_LENGTH)
with contextlib.redirect_stdout(io.StringIO()):
    train(model, data, torch.device("cpu"), num_epochs=NUM_EPOCHS)
x = data.x_train.clone().requires_grad_(True)
model(x).sum().backward()  # 예측한 종가를 각 날의 입력으로 미분
g = x.grad.norm(dim=(0, 2))
print("   예측한 종가가 각 날의 입력에 얼마나 민감한가 (학습 샘플 200개)")
for t, v in enumerate(g.tolist(), start=1):
    print(f"     {t}일째 입력: {v:7.3f}  {'█' * max(1, round(v / g.max().item() * 40))}")
print(f"   → 가장 큰 것은 마지막 날이다. 첫날은 그 {g[0] / g[-1]:.2f}배다")
print(
    "   → 길이가 5 뿐이고, 출력층이 5일의 은닉 상태를 모두 직접 본다. 기울기가 사라질 만큼 먼 길이 없다"
)

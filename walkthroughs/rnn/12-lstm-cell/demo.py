import unicodedata

import torch
from _common import load_kospi
from lstm import LSTM
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다


def pad(text, width):
    """한글은 화면에서 두 칸을 차지하므로 그만큼 빼고 공백을 채운다."""
    wide = sum(unicodedata.east_asian_width(ch) in "WF" for ch in text)
    return text + " " * max(0, width - len(text) - wide)


def fmt(t):
    return " ".join(f"{v:+.3f}" for v in t.tolist())


data = load_kospi()
window = data.x_train[0]  # 첫 번째 학습 샘플: 5일 × 특징 4개
H = 8

print("1) LSTM(input_size=4, hidden_size=8, num_layers=1, sequence_length=5) 안의 nn.LSTM")
model = LSTM(input_size=4, hidden_size=H, num_layers=1, sequence_length=5)
for name, p in model.lstm.named_parameters():
    print(f"   {name:<13} {tuple(p.shape)}")
n_lstm = sum(p.numel() for p in model.lstm.parameters())
print(f"   파라미터 수: {n_lstm}  = 4 × 112  ← 5단계의 nn.RNN(112개)이 네 벌 들어 있다")
print(
    "   → 행이 8 이 아니라 32 다. 8칸짜리 계산 네 개(입력 게이트, 망각 게이트, 후보, 출력 게이트)를 세로로 쌓았다"
)
print()

W, U, b_w, b_u = (p.detach() for p in model.lstm.parameters())

print("2) 첫째 날을 손으로 계산")
x1 = window[0]
h0, c0 = torch.zeros(H), torch.zeros(H)  # 은닉 상태와 셀 상태, 둘 다 0에서 시작
z = W @ x1 + b_w + U @ h0 + b_u  # 32칸: RNN 의 tanh 안쪽과 같은 식을 네 벌
i, f, g, o = z[:H], z[H : 2 * H], z[2 * H : 3 * H], z[3 * H :]  # 8칸씩 넷으로 자른다
i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)  # 게이트: 0~1
g = torch.tanh(g)  # 후보: -1~1
c1 = f * c0 + i * g  # 셀 상태: 옛것을 f 만큼 남기고, 새 후보를 i 만큼 더한다
h1 = o * torch.tanh(c1)  # 은닉 상태: 셀 상태를 o 만큼 내보낸다
print(f"   z = W x1 + b_W + U h0 + b_U  모양 {tuple(z.shape)}  → 8칸씩 넷으로 자른다")
print(f"   i = sigmoid(z[ 0: 8])  입력 게이트: {fmt(i)}")
print(f"   f = sigmoid(z[ 8:16])  망각 게이트: {fmt(f)}")
print(f"   g = tanh   (z[16:24])  후보       : {fmt(g)}")
print(f"   o = sigmoid(z[24:32])  출력 게이트: {fmt(o)}")
print(f"   c1 = f * c0 + i * g              : {fmt(c1)}")
print(f"   h1 = o * tanh(c1)                : {fmt(h1)}")
print("   → 게이트 셋은 sigmoid 라 0~1 이다. 0 이면 막고 1 이면 그대로 통과시키는 비율로 쓴다")
print()

print("3) nn.LSTM 과 비교")
with torch.no_grad():
    out, (hn, cn) = model.lstm(x1.view(1, 1, 4))
print(f"   out {tuple(out.shape)}, hn {tuple(hn.shape)}, cn {tuple(cn.shape)}")
print(f"   h1 과 out 의 차이: {(out[0, 0] - h1).abs().max():.1e}")
print(f"   c1 과 cn  의 차이: {(cn[0, 0] - c1).abs().max():.1e}")
print("   → 같은 계산이다. nn.LSTM 은 은닉 상태 말고 셀 상태 cn 도 돌려준다")
print()

print("4) 5일을 모두 넣으면: 돌려주는 것이 셋이다")
x = data.x_train[:3]
with torch.no_grad():
    out, (hn, cn) = model.lstm(x)
print(f"   입력 {tuple(x.shape)}")
print(f"   out {tuple(out.shape)}  ← [배치, 시퀀스 길이, 은닉 크기]  모든 시점의 은닉 상태 h")
print(f"   hn  {tuple(hn.shape)}  ← [층 수, 배치, 은닉 크기]         마지막 시점의 h")
print(f"   cn  {tuple(cn.shape)}  ← [층 수, 배치, 은닉 크기]         마지막 시점의 셀 상태 c")
print(f"   out[:, -1] 과 hn[0] 의 차이: {(out[:, -1] - hn[0]).abs().max():.1e}")
print(
    "   → out 과 hn 은 RNN 과 똑같다. cn 만 새로 생겼다. 중간 시점의 셀 상태는 밖으로 나오지 않는다"
)
print()

print("5) 셀 상태의 식에는 tanh 도 행렬 곱도 없다:  c_t = f * c_(t-1) + i * g")
print("   한 칸 거슬러 갈 때 셀 상태의 기울기에 곱해지는 것은 f 하나다. f 가 1 이면 줄지 않는다")
print("   11단계와 같은 방법으로 '첫 시점 입력의 기울기 / 마지막 시점 입력의 기울기'를 잰다")


def gradient_ratio(layer, length):
    torch.manual_seed(0)
    x = torch.randn(32, length, 4, requires_grad=True)
    out, _ = layer(x)
    out[:, -1].sum().backward()
    g = x.grad.norm(dim=(0, 2))
    return (g[0] / g[-1]).item()


def mean_forget_gate(layer):
    """무작위 입력 한 시점에서 망각 게이트 값의 평균"""
    torch.manual_seed(0)
    x = torch.randn(32, 4)
    z = x @ layer.weight_ih_l0.T + layer.bias_ih_l0 + layer.bias_hh_l0
    return torch.sigmoid(z[:, H : 2 * H]).mean().item()


def make_lstm(forget_bias=None):
    torch.manual_seed(0)
    layer = nn.LSTM(4, H, batch_first=True)
    if forget_bias is not None:
        with torch.no_grad():  # 편향 32칸 가운데 8~16번째가 망각 게이트 몫이다
            layer.bias_ih_l0[H : 2 * H].fill_(forget_bias)
            layer.bias_hh_l0[H : 2 * H].zero_()
    return layer


torch.manual_seed(0)
layers = {
    "nn.RNN": nn.RNN(4, H, batch_first=True),
    "nn.LSTM (기본 초기화)": make_lstm(),
    "nn.LSTM (망각 편향 3)": make_lstm(3.0),
    "nn.LSTM (망각 편향 5)": make_lstm(5.0),
}
print()
print(f"   {pad('층', 24)}{pad('망각 게이트 평균', 18)}  길이 5     길이 20    길이 50    길이 100")
for name, layer in layers.items():
    f_mean = "-" if name == "nn.RNN" else f"{mean_forget_gate(layer):.2f}"
    ratios = "  ".join(f"{gradient_ratio(layer, length):9.2e}" for length in (5, 20, 50, 100))
    print(f"   {pad(name, 24)}{f_mean:^18}{ratios}")
print(
    "   → 기본 초기화의 nn.LSTM 은 망각 게이트가 0.5 근처에서 시작한다. 셀 상태가 한 칸마다 절반이 되므로"
)
print("     RNN 보다는 느리지만 역시 0 으로 간다")
print(
    "   → 망각 게이트를 1 가까이 열어 두면(편향 3 → 0.95, 편향 5 → 0.99) 100칸을 거슬러 가도 기울기가 남는다"
)
print(
    "   → LSTM 이라서 저절로 되는 것이 아니다. 기울기가 지나갈 길이 있고, 그 길을 여닫는 값을 학습으로 정한다"
)

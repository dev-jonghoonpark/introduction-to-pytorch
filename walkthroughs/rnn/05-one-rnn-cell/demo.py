import torch
from _common import load_kospi
from rnn import VanillaRNN

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)


def fmt(t):
    return " ".join(f"{v:+.4f}" for v in t.tolist())


data = load_kospi()
window = data.x_train[0]  # 첫 번째 학습 샘플: 5일 × 특징 4개

print("1) VanillaRNN(input_size=4, hidden_size=8, num_layers=1): 안에 nn.RNN 하나가 들어 있다")
model = VanillaRNN(input_size=4, hidden_size=8, num_layers=1)
names = {"weight_ih_l0": "W", "weight_hh_l0": "U", "bias_ih_l0": "b_W", "bias_hh_l0": "b_U"}
for name, p in model.rnn.named_parameters():
    print(f"   {name:<13} {tuple(p.shape)!s:<7} ← {names[name]}")
print(f"   파라미터 수: {sum(p.numel() for p in model.parameters())}  = 8×4 + 8×8 + 8 + 8")
print("   → W 는 오늘의 입력(4칸)을, U 는 어제까지의 은닉 상태(8칸)를 은닉 상태 8칸으로 바꾼다")
print()

W, U, b_w, b_u = (p.detach() for p in model.rnn.parameters())

print("2) 첫째 날을 손으로 계산: h1 = tanh(W x1 + b_W + U h0 + b_U)")
x1 = window[0]  # 첫째 날의 특징 4개
h0 = torch.zeros(8)  # 아직 본 것이 없으므로 0에서 시작한다
h1 = torch.tanh(W @ x1 + b_w + U @ h0 + b_u)
print(f"   x1 {tuple(x1.shape)}: {fmt(x1)}   ← 시가, 고가, 저가, 거래량(0~1 눈금)")
print(f"   h0 {tuple(h0.shape)}: 모두 0")
print(f"   h1 {tuple(h1.shape)}: {fmt(h1)}")
print("   → 숫자 4개가 8개가 됐다. tanh 를 거쳤으므로 모두 -1 과 1 사이다")
print()

print("3) 같은 입력을 nn.RNN 에 넣기")
with torch.no_grad():
    out, hn = model.rnn(x1.view(1, 1, 4))  # [배치 1, 길이 1, 특징 4]
print(f"   입력 {tuple(x1.view(1, 1, 4).shape)} → out {tuple(out.shape)}")
print(f"   nn.RNN: {fmt(out[0, 0])}")
print(f"   손계산: {fmt(h1)}")
print(f"   차이의 최댓값: {(out[0, 0] - h1).abs().max():.1e}  ← 같은 계산이다")
print()

print("4) 둘째 날: 이번에는 h0 자리에 방금 구한 h1 이 들어간다")
x2 = window[1]
h2 = torch.tanh(W @ x2 + b_w + U @ h1 + b_u)
h2_forget = torch.tanh(W @ x2 + b_w + U @ h0 + b_u)  # 첫째 날을 잊고 0에서 다시 시작한 경우
with torch.no_grad():
    out, hn = model.rnn(window[:2].view(1, 2, 4))  # 이틀 치를 한 번에
print(f"   손계산 h2          : {fmt(h2)}")
print(f"   nn.RNN 의 둘째 시점: {fmt(out[0, 1])}")
print(f"   차이의 최댓값: {(out[0, 1] - h2).abs().max():.1e}")
print(f"   h1 대신 0 을 넣으면: {fmt(h2_forget)}")
print(
    f"   → h1 을 넣었을 때와 최대 {(h2 - h2_forget).abs().max():.3f} 다르다. 둘째 날의 결과에 첫째 날이 들어 있다"
)
print()

print("5) 순서를 바꾸면 결과가 달라진다")
h_ab = torch.tanh(W @ x2 + b_w + U @ torch.tanh(W @ x1 + b_w + b_u) + b_u)  # 첫째 날 → 둘째 날
h_ba = torch.tanh(W @ x1 + b_w + U @ torch.tanh(W @ x2 + b_w + b_u) + b_u)  # 둘째 날 → 첫째 날
print(f"   첫째 날 → 둘째 날: {fmt(h_ab)}")
print(f"   둘째 날 → 첫째 날: {fmt(h_ba)}")
print("   → 같은 이틀이어도 순서가 다르면 은닉 상태가 다르다. 완전 연결층에는 없던 성질이다")

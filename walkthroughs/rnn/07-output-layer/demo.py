import torch
from _common import load_kospi
from rnn import VanillaRNN

torch.manual_seed(0)

data = load_kospi()
x, y = data.x_train[:3], data.y_train[:3]

print("1) 지금까지의 출력과 정답의 모양이 맞지 않는다")
model = VanillaRNN(input_size=4, hidden_size=8, num_layers=2, sequence_length=5)
with torch.no_grad():
    out, _ = model.rnn(x)
print(f"   RNN 의 out {tuple(out.shape)}  ← 샘플마다 숫자 5 × 8 = 40개")
print(f"   정답 y     {tuple(y.shape)}     ← 샘플마다 숫자 1개(다음 날 종가)")
print()

print("2) out 을 한 줄로 펴고 nn.Linear(40, 1) 에 넣는다")
flat = out.reshape(out.size(0), -1)
print(f"   out.reshape(배치, -1): {tuple(out.shape)} → {tuple(flat.shape)}")
same = torch.equal(flat[0], torch.cat([out[0, t] for t in range(5)]))
print(f"   flat[0] == (첫째 날 8칸, 둘째 날 8칸, ..., 다섯째 날 8칸을 이어 붙인 것): {same}")
with torch.no_grad():
    pred = model.fc(flat)
print(f"   self.fc(flat): {tuple(flat.shape)} → {tuple(pred.shape)}")
print()

print("3) model(x) 는 이 과정을 한 번에 한다")
with torch.no_grad():
    y_hat = model(x)
print(f"   입력 {tuple(x.shape)} → 출력 {tuple(y_hat.shape)}  ← 정답과 같은 모양")
print(f"   위에서 손으로 이어 붙인 결과와의 차이: {(y_hat - pred).abs().max():.1e}")
print()

print("4) 파라미터 수")
n_rnn = sum(p.numel() for p in model.rnn.parameters())
n_fc = sum(p.numel() for p in model.fc.parameters())
print(f"   nn.RNN (2층)     : {n_rnn}")
print(f"   nn.Linear(40, 1) : {n_fc}  = 40 + 1")
print(f"   합계             : {n_rnn + n_fc}")
print()

print("5) 학습 전의 예측")
print("   샘플   예측       정답")
for i in range(3):
    print(f"     {i}   {y_hat[i, 0]:+.4f}    {y[i, 0]:.4f}")
with torch.no_grad():
    mse = torch.nn.functional.mse_loss(model(data.x_train), data.y_train).item()
print(f"   학습 샘플 200개의 평균 제곱 오차(MSE): {mse:.4f}")
print("   → 가중치가 무작위라 예측이 정답과 상관없다. 다음 단계에서 이 오차를 줄인다")

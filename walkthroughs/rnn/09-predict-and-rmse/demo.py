import os
import shutil
from pathlib import Path

import numpy as np
import torch
from _common import evaluate, load_kospi, plot_prediction, predict, read_kospi, train
from rnn import VanillaRNN

from ptintro import OUTPUT_DIR, set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
set_seed(42)
device = torch.device("cpu")
L, N_TRAIN = 5, 200


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


data = load_kospi(L, N_TRAIN)
model = VanillaRNN(data.input_size, hidden_size=8, num_layers=2, sequence_length=L).to(device)
print("※ 8단계와 같은 설정으로 300 에폭 학습한 모델을 평가한다")
train(model, data, device, num_epochs=300)
print()

print("1) predict(model, x, device): 기울기 없이, eval 모드로 예측만 한다")
pred = predict(model, data.x_test, device)
print(f"   입력 {tuple(data.x_test.shape)} → 예측 {tuple(pred.shape)}")
print(f"   requires_grad: {pred.requires_grad}, model.training: {model.training}")
print("   앞 3개 (0~1 눈금):", " ".join(f"{v:.4f}" for v in pred[:3, 0].tolist()))
print()

print("2) evaluate(model, data, device): 눈금을 되돌려 지수 포인트로 잰다")
print("-" * 52)
result = evaluate(model, data, device)
print("-" * 52)
print("   돌려받은 것:", ", ".join(f"{k} {v.shape}" for k, v in result.items()))
print("   테스트 구간 앞 3일  예측:", " ".join(f"{v:8.2f}" for v in result["테스트"][:3]))
print("                      정답:", " ".join(f"{v:8.2f}" for v in result["테스트_정답"][:3]))
print("   → RMSE 는 오차를 제곱해 평균 내고 제곱근을 씌운 값이다. 단위가 지수 포인트라 읽기 쉽다")
train_rmse = rmse(result["학습"], result["학습_정답"])
test_rmse = rmse(result["테스트"], result["테스트_정답"])
print(
    f"   → 학습 구간 {train_rmse:.1f}, 테스트 구간 {test_rmse:.1f}. 본 적 없는 구간에서 {test_rmse / train_rmse:.1f}배로 커진다"
)
print()

print("3) 비교할 기준: '오늘 종가 = 어제 종가'라고 찍기")
close = read_kospi()[1][:, 0]
# i번째 샘플의 정답은 (i + L)번째 날, 그 전날은 (i + L - 1)번째 날
naive_train = rmse(close[L - 1 : L - 1 + N_TRAIN], close[L : L + N_TRAIN])
naive_test = rmse(close[L - 1 + N_TRAIN : -1], close[L + N_TRAIN :])
print("                         학습 구간    테스트 구간")
print(f"   RNN                   {train_rmse:7.1f}      {test_rmse:7.1f}")
print(f"   어제 종가 그대로       {naive_train:7.1f}      {naive_test:7.1f}")
print(
    f"   → 학습 구간에서는 거의 같다({train_rmse:.1f} 대 {naive_train:.1f}). 테스트 구간에서는 어제 종가를 그대로 쓰는 쪽이 낫다"
)
print("   → 조건은 다르다. 이 모델의 입력에는 종가가 없다(시가·고가·저가·거래량뿐이다)")
print(
    "   → 그래도 300 에폭 학습한 모델이 '어제와 같다'보다 낫지 않다는 것은 그대로 받아들여야 한다"
)
print()

print("4) 테스트 오차는 어디서 나오나: 학습 때 본 범위 안과 밖")
truth, guess = result["테스트_정답"], result["테스트"]
lo, hi = data.y_scaler.data_min_[0], data.y_scaler.data_max_[0]
groups = [
    (f"범위 안 ({lo:.0f} ~ {hi:.0f})", (truth >= lo) & (truth <= hi)),
    (f"범위 아래 (< {lo:.0f})", truth < lo),
    (f"범위 위 (> {hi:.0f})", truth > hi),
]
print("   정답이 놓인 곳              날 수    RMSE    평균 오차(예측 - 정답)")
for name, mask in groups:
    bias = float(np.mean(guess[mask] - truth[mask]))
    print(f"   {name:<24} {mask.sum():4d}  {rmse(guess[mask], truth[mask]):7.1f}      {bias:+7.1f}")
in_rmse = rmse(guess[groups[0][1]], truth[groups[0][1]])
print(
    f"   → 범위 안에서도 {in_rmse:.1f}로 학습 구간({train_rmse:.1f})의 두 배쯤이다. 범위 밖에서는 70을 넘는다"
)
print(
    "   → 아래로 벗어난 날에는 높게(+), 위로 벗어난 날에는 낮게(-) 예측한다. 본 적 없는 값 쪽으로 따라가지 못한다"
)
print()

print("5) plot_prediction(result, 이름): 실제 종가와 예측을 겹쳐 그린다")
plot_prediction(result, "01_vanilla_rnn")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_DIR / "ch07" / "01_vanilla_rnn_prediction.png", image_dir / "prediction.png")
print("[[image:prediction]]")
print(
    "   → 점선 왼쪽(학습 구간)은 거의 겹친다. 오른쪽에서는 급락한 바닥과 그 뒤의 고점을 따라가지 못한다"
)

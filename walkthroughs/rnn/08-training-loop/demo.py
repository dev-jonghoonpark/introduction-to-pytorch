import math
import os
import shutil
from pathlib import Path

import torch
from _common import load_kospi, plot_loss, train
from rnn import VanillaRNN

from ptintro import OUTPUT_DIR, set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
set_seed(42)
device = torch.device("cpu")

data = load_kospi(sequence_length=5, n_train=200)
model = VanillaRNN(data.input_size, hidden_size=8, num_layers=2, sequence_length=5).to(device)

print("1) 학습 전")
with torch.no_grad():
    before = torch.nn.functional.mse_loss(model(data.x_train), data.y_train).item()
print(f"   학습 샘플 200개의 MSE: {before:.5f}")
print("   배치 크기 20 → 한 에폭에 200 / 20 = 10번 갱신")
print()

print("2) train(model, data, device, num_epochs=300): 완성본과 같은 300 에폭")
print("-" * 40)
losses = train(model, data, device, num_epochs=300)
print("-" * 40)
print(f"   돌려받은 losses: 길이 {len(losses)}  ← 에폭마다 하나")
print(f"   갱신 횟수: 10 × 300 = {10 * 300:,}번")
print()

print("3) 손실이 얼마나 줄었나")
for epoch in (1, 2, 5, 10, 50, 300):
    print(f"   에폭 {epoch:3d}: {losses[epoch - 1]:.5f}")
print(
    f"   → 1 에폭 {losses[0]:.5f} 에서 300 에폭 {losses[-1]:.5f} 로, {losses[0] / losses[-1]:.0f}분의 1이 됐다"
)
print(f"   → 처음 10 에폭에 대부분 줄고({losses[0]:.4f} → {losses[9]:.4f}) 그 뒤로는 천천히 준다")
print()

print("4) 이 손실은 지수로 몇 포인트인가")
span = data.y_scaler.data_range_[
    0
]  # 0~1 눈금의 1이 지수로 몇 포인트인지 (학습 구간의 최댓값 - 최솟값)
print(f"   MSE {losses[-1]:.5f} 의 제곱근 = {math.sqrt(losses[-1]):.4f}  (0~1 눈금)")
print(f"   0~1 눈금의 1 은 {span:.2f} 포인트이므로 약 {math.sqrt(losses[-1]) * span:.0f} 포인트")
print("   → 1단계에서 본 하루 변동(평균 18.9 포인트)과 비슷한 크기다")
print()

print("5) plot_loss(losses, 이름): 손실 곡선 (세로축은 로그 눈금)")
plot_loss(losses, "01_vanilla_rnn")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_DIR / "ch07" / "01_vanilla_rnn_loss.png", image_dir / "loss.png")
print("[[image:loss]]")
print()

print("6) 그런데 이것은 학습에 쓴 200개에 대한 숫자다")
print("   학습에 쓰지 않은 뒤쪽 226개를 얼마나 맞히는지는 아직 모른다. 다음 단계에서 잰다")

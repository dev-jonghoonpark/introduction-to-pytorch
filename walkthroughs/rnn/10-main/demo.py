import contextlib
import io
import os
import shutil
from pathlib import Path

import numpy as np
import rnn
import torch
from _common import evaluate, load_kospi, train

from ptintro import OUTPUT_DIR, QUICK, ROOT, epochs, set_seed

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

print("1) 맨 위에 모은 설정값")
for name in ("SEQUENCE_LENGTH", "N_TRAIN", "HIDDEN_SIZE", "NUM_LAYERS", "NUM_EPOCHS"):
    print(f"   {name:<16} = {getattr(rnn, name)}")
print(f"   QUICK = {QUICK} → epochs(NUM_EPOCHS, quick=20) = {epochs(rnn.NUM_EPOCHS, quick=20)}")
print("   → 이 demo 는 줄이지 않고 완성본 그대로 300 에폭을 돈다. CPU 에서 몇 초면 끝난다")
print()

print("2) rnn.main() 실행 (두 점선 사이가 main() 이 찍은 것)")
print("-" * 60)
rnn.main()
print("-" * 60)
print("   → 8단계, 9단계의 demo 가 손으로 이어 붙였던 순서 그대로다. 숫자도 같다")
print()

print("3) main() 이 남긴 그림 두 장")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
for name in ("01_vanilla_rnn_loss", "01_vanilla_rnn_prediction"):
    path = OUTPUT_DIR / "ch07" / f"{name}.png"
    print(f"   {path.relative_to(ROOT)}  {path.stat().st_size / 1024:.1f} KB")
shutil.copy(OUTPUT_DIR / "ch07" / "01_vanilla_rnn_prediction.png", image_dir / "prediction.png")
print("[[image:prediction]]")
print()

print("4) 시드만 바꿔서 다시 학습하면 (가중치의 초깃값과 배치 순서가 달라진다)")
print("   시드   학습 RMSE   테스트 RMSE")
device = torch.device("cpu")
test_rmses = []
for seed in (42, 0, 1, 2, 3):
    set_seed(seed)
    data = load_kospi(rnn.SEQUENCE_LENGTH, rnn.N_TRAIN)
    model = rnn.VanillaRNN(data.input_size, rnn.HIDDEN_SIZE, rnn.NUM_LAYERS, rnn.SEQUENCE_LENGTH)
    with contextlib.redirect_stdout(io.StringIO()):  # train(), evaluate() 가 찍는 줄은 가린다
        train(model, data, device, num_epochs=rnn.NUM_EPOCHS)
        result = evaluate(model, data, device)
    tr = float(np.sqrt(np.mean((result["학습"] - result["학습_정답"]) ** 2)))
    te = float(np.sqrt(np.mean((result["테스트"] - result["테스트_정답"]) ** 2)))
    test_rmses.append(te)
    print(f"   {seed:4d}    {tr:7.1f}      {te:7.1f}")
print(f"   → 테스트 RMSE 가 시드에 따라 {min(test_rmses):.1f} ~ {max(test_rmses):.1f} 로 달라진다")
print(f"     평균 {np.mean(test_rmses):.1f}, 표준편차 {np.std(test_rmses, ddof=1):.1f} (시드 5개)")
print("   → 모델을 바꿔서 이 폭보다 작은 차이가 났다면 모델 덕분이라고 말할 수 없다")

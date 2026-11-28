import os
import shutil
from pathlib import Path

import torch
from resnet import ConvNet, ResidualBlock, fit, make_loaders, plot_history, plot_predictions
from torch.utils.data import DataLoader, TensorDataset

from ptintro import OUTPUT_DIR

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_TRAIN, N_TEST, EPOCHS = 3000, 1000, 5
print(
    f"※ demo는 그릴 것이 있도록 작은 모델을 짧게 학습한다: ConvNet(ResidualBlock, [1, 1, 1, 1], width=8), 학습용 {N_TRAIN:,}장, {EPOCHS}에폭"
)
print()


def take(dataset, n):
    xs, ys = zip(*[dataset[i] for i in range(n)])
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


full_train, full_test = make_loaders()
trainloader = DataLoader(take(full_train.dataset, N_TRAIN), batch_size=128, shuffle=True)
testloader = DataLoader(take(full_test.dataset, N_TEST), batch_size=128, shuffle=False)

print("1) fit이 돌려주는 기록")
model = ConvNet(ResidualBlock, [1, 1, 1, 1], width=8).to(device)
losses, accuracies = fit(model, trainloader, testloader, EPOCHS, device)
print(f"   losses     = [{', '.join(f'{v:.3f}' for v in losses)}]")
print(f"   accuracies = [{', '.join(f'{v:.2f}' for v in accuracies)}]")
print()

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)

print("2) plot_history(losses, accuracies)")
plot_history(losses, accuracies)
shutil.copy(OUTPUT_DIR / "ch06" / "resnet_history.png", image_dir / "history.png")
print("[[image:history]]")
print(
    "   → 왼쪽은 학습 손실, 오른쪽은 평가 정확도다. 에폭이 지날수록 손실은 내려가고 정확도는 올라간다"
)
print()

print("3) plot_predictions(model, testloader, device)")
plot_predictions(model, testloader, device)
shutil.copy(OUTPUT_DIR / "ch06" / "resnet_predictions.png", image_dir / "predictions.png")
print("[[image:predictions]]")
inputs, targets = next(iter(testloader))
with torch.no_grad():
    predicted = model.eval()(inputs[:24]).argmax(dim=1)
hit = (predicted == targets[:24]).sum().item()
print(
    f"   → 평가용 앞의 24장 가운데 {hit}장을 맞혔다 (초록). 빨강은 틀린 것이고 괄호 안이 정답이다"
)
print(
    f"   → 전체 {N_TEST:,}장의 정확도 {accuracies[-1]:.2f}%와 비슷한 비율이다. 숫자 하나로 보던 것을 사진으로 본다"
)

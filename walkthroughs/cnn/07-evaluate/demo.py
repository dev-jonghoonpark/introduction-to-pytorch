import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from resnet import CLASSES, ConvNet, PlainBlock, evaluate, make_loaders, train_one_epoch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_TRAIN, N_TEST, EPOCHS = 3000, 1000, 4
print(
    f"※ demo는 학습용 앞의 {N_TRAIN:,}장으로 {EPOCHS}에폭 학습하고, 평가용 앞의 {N_TEST:,}장으로 잰다. 모델은 6단계와 같다"
)
print()


def take(dataset, n):
    xs, ys = zip(*[dataset[i] for i in range(n)])
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


full_train, full_test = make_loaders()
trainset, testset = take(full_train.dataset, N_TRAIN), take(full_test.dataset, N_TEST)
loader = DataLoader(trainset, batch_size=128, shuffle=True)
testloader = DataLoader(testset, batch_size=128, shuffle=False)

model = ConvNet(PlainBlock, [1, 1, 1, 1], width=8).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("1) 학습 전: evaluate(model, testloader, device)")
correct, total = evaluate(model, testloader, device)
print(
    f"   correct 모양 {tuple(correct.shape)}, total 모양 {tuple(total.shape)}  ← 클래스마다 (맞힌 장수, 전체 장수)"
)
print(
    f"   정확도 = correct.sum() / total.sum() = {correct.sum():.0f} / {total.sum():.0f} = {100 * correct.sum() / total.sum():.2f}%"
)
before = (100 * correct.sum() / total.sum()).item()
print()

print(f"2) {EPOCHS}에폭 학습")
for epoch in range(1, EPOCHS + 1):
    mean_loss = train_one_epoch(model, loader, criterion, optimizer, device)
    correct, total = evaluate(model, testloader, device)
    print(
        f"   에폭 {epoch}: 학습 손실 {mean_loss:.3f} | 평가 정확도 {100 * correct.sum() / total.sum():5.2f}%"
    )
print(
    f"   → 학습 전 {before:.2f}%였던 정확도가 {100 * correct.sum() / total.sum():.2f}%가 됐다. 한 번도 학습에 쓰지 않은 사진으로 잰 값이다"
)
print()

print("3) 클래스별로 나눠 보면")
print("   클래스    맞힌 장수 / 전체    정확도")
for name, c, t in zip(CLASSES, correct, total):
    print(f"   {name:<6}      {c:4.0f} / {t:4.0f}      {100 * c / t:5.1f}%")
accuracy = 100 * correct.sum() / total.sum()
print(f"   전체        {correct.sum():4.0f} / {total.sum():4.0f}      {accuracy:5.1f}%")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.bar(CLASSES, (100 * correct / total).tolist())
ax.axhline(10, color="gray", linestyle="--", linewidth=1)
ax.set_ylim(0, 100)
ax.text(-0.4, 13, "chance 10%", ha="left", fontsize=8, color="gray")
ax.set_ylabel("test accuracy (%)")
fig.savefig(image_dir / "per-class.png", dpi=100, bbox_inches="tight")
print("[[image:per-class]]")
best, worst = (correct / total).argmax(), (correct / total).argmin()
print(
    f"   → 전체 숫자 하나로는 안 보이는 것이 보인다. 가장 잘 맞히는 클래스는 {CLASSES[best]}({100 * correct[best] / total[best]:.1f}%), "
    f"가장 못 맞히는 클래스는 {CLASSES[worst]}({100 * correct[worst] / total[worst]:.1f}%)다"
)
print()

print("4) 학습에 쓴 사진과 처음 보는 사진")
train_correct, train_total = evaluate(model, DataLoader(trainset, batch_size=128), device)
print(f"   학습용 {N_TRAIN:,}장의 정확도: {100 * train_correct.sum() / train_total.sum():.2f}%")
print(f"   평가용 {N_TEST:,}장의 정확도: {accuracy:.2f}%")
print("   → 모델의 실력은 평가용 숫자로 말한다. 학습용 숫자는 본 문제를 다시 푼 점수다")
print()

print("5) evaluate 안의 model.eval() 을 빼먹으면")


@torch.no_grad()
def accuracy_in(mode, batch_size):
    model.train(mode == "train")
    hit = 0
    for inputs, targets in DataLoader(testset, batch_size=batch_size):
        hit += (model(inputs).argmax(dim=1) == targets).sum().item()
    return 100 * hit / len(testset)


state = {k: v.clone() for k, v in model.state_dict().items()}
print("   평가 배치 크기      eval 모드      train 모드")
for batch_size in (500, 16, 2):
    e = accuracy_in("eval", batch_size)
    t = accuracy_in("train", batch_size)
    model.load_state_dict(state)  # train 모드로 돌리면 배치 정규화의 기록이 바뀌므로 되돌린다
    print(f"        {batch_size:>3}            {e:5.2f}%         {t:5.2f}%")
print("   → eval 모드에서는 사진을 몇 장씩 묶어 넣든 결과가 같다")
print(
    "   → train 모드의 배치 정규화는 '지금 들어온 배치'의 평균과 분산을 쓴다. 같은 사진도 함께 들어온 사진에 따라 답이 달라진다"
)
bn = model.base[1]
print(
    f"   배치 정규화가 학습 중에 적어 둔 평균(running_mean)의 앞 4칸: {' '.join(f'{v:+.3f}' for v in bn.running_mean[:4].tolist())}"
)
print("   → eval 모드는 이 기록을 쓴다. 그래서 사진 한 장만 넣어도 계산이 된다")

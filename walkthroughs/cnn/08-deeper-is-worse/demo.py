import torch
from resnet import ConvNet, PlainBlock, fit, make_loaders
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

N_TRAIN, N_TEST, BATCH, EPOCHS = 1000, 500, 50, 4
print(
    f"※ demo는 학습용 앞의 {N_TRAIN:,}장(배치 {BATCH}장)으로 {EPOCHS}에폭, 모두 {N_TRAIN // BATCH * EPOCHS}번만 갱신한다. 평가도 앞의 {N_TEST:,}장만 쓴다."
)
print("   모델의 width는 8이다. 숫자가 작은 것은 그래서다. 여기서 볼 것은 두 모델의 차이다")
print()


def take(dataset, n):
    xs, ys = zip(*[dataset[i] for i in range(n)])
    return TensorDataset(torch.stack(xs), torch.tensor(ys))


def count(module):
    return sum(p.numel() for p in module.parameters())


full_train, full_test = make_loaders()
trainset, testset = take(full_train.dataset, N_TRAIN), take(full_test.dataset, N_TEST)
testloader = DataLoader(testset, batch_size=500)

results = {}
for i, num_blocks in enumerate(([1, 1, 1, 1], [4, 4, 4, 4]), start=1):
    layers = 2 * sum(num_blocks) + 2
    torch.manual_seed(0)
    model = ConvNet(PlainBlock, num_blocks, width=8)
    order = torch.Generator().manual_seed(0)  # 두 모델이 같은 순서의 배치를 보게 한다
    trainloader = DataLoader(trainset, batch_size=BATCH, shuffle=True, generator=order)
    print(
        f"{i}) {layers}층: fit(ConvNet(PlainBlock, {num_blocks}, width=8), ...)   파라미터 {count(model):,}개"
    )
    losses, accuracies = fit(model, trainloader, testloader, EPOCHS, device)
    results[layers] = (count(model), losses[-1], accuracies[-1])
    print()

print("3) 나란히 놓으면")
print("   층 수    파라미터     마지막 에폭의 학습 손실    평가 정확도")
for layers, (n, loss, acc) in results.items():
    print(f"    {layers}     {n:>8,}          {loss:.3f}               {acc:5.2f}%")
print(
    f"   → 34층은 파라미터가 {results[34][0] / results[10][0]:.1f}배인데 학습 손실이 더 높다 ({results[10][1]:.3f} < {results[34][1]:.3f})"
)
print(
    "   → 과적합이 아니다. 과적합이면 학습 손실은 낮고 평가 정확도만 나빠야 한다. 여기서는 학습 자체가 덜 됐다"
)
print(
    "   → 이상한 일이다. 34층에서 더한 블록 12개가 '입력을 그대로 내보내기'만 해도 10층과 같은 결과는 나와야 한다"
)
print()

print("4) 단서: 학습 전, 손실의 기울기가 맨 앞 층과 맨 뒤 층에 얼마나 크게 닿는가")
images, labels = next(iter(DataLoader(trainset, batch_size=128)))
print("   층 수    맨 앞 합성곱의 기울기 크기    맨 뒤 Linear의 기울기 크기     앞 / 뒤")
for num_blocks in ([1, 1, 1, 1], [4, 4, 4, 4], [7, 7, 7, 7]):
    torch.manual_seed(0)
    model = ConvNet(PlainBlock, num_blocks, width=8)
    nn.functional.cross_entropy(model(images), labels).backward()
    front = model.base[0].weight.grad.norm().item()
    back = model.head[2].weight.grad.norm().item()
    print(
        f"    {2 * sum(num_blocks) + 2}            {front:10.3f}                  {back:8.3f}            {front / back:8.1f}"
    )
print(
    "   → 기울기는 뒤에서 앞으로 층을 하나씩 거슬러 가며 계산된다. 지나는 층이 많을수록 크기가 제멋대로 변한다"
)
print(
    "   → 10층에서는 앞과 뒤가 비슷하다. 58층에서는 앞쪽 기울기가 뒤쪽의 2,000배다. 층마다 고쳐야 할 양의 눈금이 전혀 다르다"
)

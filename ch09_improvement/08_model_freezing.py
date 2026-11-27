"""9.3.2 모델 프리징(Model Freezing)

사전 학습 모델의 일부 층을 얼려서(requires_grad=False) 학습되지 않게 하고 나머지만 학습한다.
ImageNet으로 학습된 ResNet-18의 합성곱 부분을 모두 얼리고 새 FC만 CIFAR-10으로 학습하면서
프리징 전후의 학습되는 파라미터 수, 에폭당 시간, 정확도를 전체 미세 조정과 비교한다.

실행: uv run python ch09_improvement/08_model_freezing.py
"""

# %%
import time

import torch
from _common import basic_transform, cifar10_loaders, count_parameters, evaluate
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ptintro import epochs, get_device, set_seed

device = get_device()
EPOCHS = epochs(3)
TRAIN_N, TEST_N = (
    2_000,
    1_000,
)  # ResNet-18은 CPU에서 느려서 데이터를 줄였다. GPU가 있으면 늘려 볼 것
print(f"장치: {device}")

# %%
# ── 얼리기 ────────────────────────────────────────────────────────────────────
# 교재는 AlexNet의 파라미터를 번호로 세어 9번까지 requires_grad=False 로 바꿨다.
# 모듈 단위로 requires_grad_(False) 를 부르면 번호를 셀 필요가 없다.
model = resnet18(weights=ResNet18_Weights.DEFAULT)
trainable, total = count_parameters(model)
print(f"프리징 전: 학습되는 파라미터 {trainable:,} / 전체 {total:,}")

model.requires_grad_(False)  # 모델 전체를 얼린다
trainable, total = count_parameters(model)
print(f"전체 프리징: 학습되는 파라미터 {trainable:,} / 전체 {total:,}")

# 새로 만든 층은 requires_grad=True 가 기본값이라 이 층만 학습된다.
model.fc = nn.Linear(model.fc.in_features, 10)
trainable, total = count_parameters(model)
print(f"FC 교체 후: 학습되는 파라미터 {trainable:,} / 전체 {total:,}")
print(f"학습되는 파라미터: {[name for name, p in model.named_parameters() if p.requires_grad]}")

# 일부만 다시 풀 수도 있다. 출력에 가까운 층일수록 과제에 특화된 특징을 담고 있어 먼저 푼다.
model.layer4.requires_grad_(True)
print(f"layer4까지 풀면: 학습되는 파라미터 {count_parameters(model)[0]:,}")
model.layer4.requires_grad_(False)


# %%
# ── 얼린 모델을 학습할 때 챙길 두 가지 ────────────────────────────────────────
def build(freeze: bool) -> tuple[nn.Module, torch.optim.Optimizer]:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    if freeze:
        model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    # (1) 옵티마이저에는 학습되는 파라미터만 넘긴다.
    #     얼린 파라미터를 넘겨도 기울기가 없어 갱신되지는 않지만, 의도가 분명해지고 불필요한 순회가 없다.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=1e-3 if freeze else 1e-4)
    return model, optimizer


def set_train_mode(model: nn.Module, freeze: bool) -> None:
    # (2) requires_grad=False 는 기울기만 막는다. 배치 정규화의 running_mean/var 는 파라미터가 아니라
    #     train() 모드에서 순전파만 해도 바뀐다. 얼린 부분은 eval() 모드로 둬야 정말로 변하지 않는다.
    if freeze:
        model.eval()
        model.fc.train()
    else:
        model.train()


def run(freeze: bool) -> None:
    set_seed(0)
    model, optimizer = build(freeze)
    criterion = nn.CrossEntropyLoss()
    bn_before = model.bn1.running_mean.clone()
    conv_before = model.conv1.weight.detach().clone()

    for epoch in range(1, EPOCHS + 1):
        set_train_mode(model, freeze)
        start = time.perf_counter()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()  # 얼린 층은 기울기를 계산하지 않아 역전파가 FC에서 끝난다
            optimizer.step()
        elapsed = time.perf_counter() - start
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(
            f"  [{epoch}/{EPOCHS}] 학습 {elapsed:.1f}초 | 평가 손실 {test_loss:.3f} | 평가 정확도 {test_acc:.2f}%"
        )

    print(f"  conv1 가중치가 그대로인가: {torch.equal(conv_before, model.conv1.weight.detach())}")
    print(f"  bn1 running_mean이 그대로인가: {torch.equal(bn_before, model.bn1.running_mean)}")


# %%
# ImageNet에서 배운 특징을 그대로 쓰므로 첫 합성곱(7x7, stride 2)도 바꾸지 않는다.
# 대신 32x32 이미지가 너무 작아지지 않게 교재처럼 64x64로 키워서 넣는다.
transform = basic_transform(size=64)
train_loader, _, test_loader = cifar10_loaders(
    train_n=TRAIN_N,
    test_n=TEST_N,
    batch_size=64,
    train_transform=transform,
    eval_transform=transform,
)

print("\n[프리징: FC만 학습]")
run(freeze=True)
print("\n[전체 미세 조정]")
run(freeze=False)
# 프리징은 한 에폭이 훨씬 빠르고 데이터가 적을 때 과적합 위험이 작다.
# 대신 사전 학습 데이터(ImageNet, 224x224)와 성격이 다른 데이터에서는 전체 미세 조정보다 정확도가 낮다.

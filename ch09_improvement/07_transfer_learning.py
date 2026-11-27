"""9.3.1 사전 학습 모델을 이용한 전이 학습

ImageNet으로 미리 학습된 ResNet-18을 불러와 마지막 FC만 CIFAR-10(10개 클래스)에 맞게 바꾸고
전체를 이어서 학습(미세 조정)한다. 같은 구조를 무작위 초기값에서 학습한 경우와 비교해
사전 학습 가중치가 얼마나 도움이 되는지 본다.

실행: uv run python ch09_improvement/07_transfer_learning.py
(처음 실행하면 사전 학습 가중치 약 45MB를 ~/.cache/torch 에 내려받는다)
"""

# %%
import torch
from _common import (
    MEAN,
    STD,
    basic_transform,
    cifar10_loaders,
    count_parameters,
    fit,
    make_resnet18,
)
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from ptintro import MODEL_DIR, epochs, get_device, set_seed

device = get_device()
EPOCHS = epochs(3)  # 교재는 20 에폭
TRAIN_N, TEST_N = (
    2_000,
    1_000,
)  # ResNet-18은 CPU에서 느려서 데이터를 줄였다. GPU가 있으면 늘려 볼 것
PATH = MODEL_DIR / "cifar10_resnet18.pth"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
print(f"장치: {device}")

# %%
# ── 사전 학습 모델 불러오기 ───────────────────────────────────────────────────
# 예전의 pretrained=True 는 없어졌고, 어떤 가중치를 쓸지 weights 로 명시한다.
# weights=None 이면 구조만 만들고 가중치는 무작위로 초기화한다.
weights = ResNet18_Weights.DEFAULT  # 현재 권장 가중치 (IMAGENET1K_V1)
pretrained = resnet18(weights=weights)
print(
    f"가중치: {weights}, ImageNet top-1 정확도 {weights.meta['_metrics']['ImageNet-1K']['acc@1']}%"
)
print(f"원래 출력층: {pretrained.fc}  ← ImageNet의 1,000개 클래스")
print(f"원래 첫 합성곱: {pretrained.conv1}")

# %%
# ── CIFAR-10에 맞게 고치기 ────────────────────────────────────────────────────
# make_resnet18(_common.py)이 마지막 FC를 10개 출력으로 바꾼다.
#   model.fc = nn.Linear(model.fc.in_features, 10)
# 새로 만든 fc만 무작위 값에서 시작하고 나머지 층은 모두 사전 학습 가중치를 물려받는다.
#
# 교재는 32x32 입력에 맞춰 첫 합성곱도 3x3으로 새로 만들었다(make_resnet18(small_input=True)).
# 그러면 conv1의 사전 학습 가중치를 버리게 되고, 데이터와 에폭이 적은 이 예제에서는 무작위 초기화와
# 차이가 거의 나지 않았다. 여기서는 conv1을 그대로 두고 대신 이미지를 64x64로 키워서 넣는다.
model = make_resnet18(num_classes=10, weights=weights, small_input=False)
print(f"\n바꾼 출력층: {model.fc}")
print(f"파라미터 수(학습되는 것, 전체): {count_parameters(model)}")

# %%
# 증식(무작위 자르기)은 학습 데이터에만 넣는다. (교재는 평가 데이터에도 RandomCrop을 적용했다.)
# 정규화는 9장의 다른 예제와 같이 평균 0.5, 표준편차 0.5를 쓴다.
train_transform = v2.Compose(
    [
        v2.ToImage(),
        v2.Resize(64, antialias=True),
        v2.RandomCrop(64, padding=8),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ]
)
train_loader, _, test_loader = cifar10_loaders(
    train_n=TRAIN_N,
    test_n=TEST_N,
    batch_size=64,
    train_transform=train_transform,
    eval_transform=basic_transform(size=64),
)
criterion = nn.CrossEntropyLoss()

# %%
# ── 사전 학습 가중치에서 시작 vs 무작위 초기값에서 시작 ───────────────────────
results = {}
for name, init_weights in [("무작위 초기화", None), ("사전 학습(ImageNet)", weights)]:
    print(f"\n[{name}]")
    set_seed(0)
    model = make_resnet18(num_classes=10, weights=init_weights, small_input=False).to(device)
    # 미세 조정은 이미 좋은 가중치를 조금만 움직이는 것이므로 학습률을 작게 잡는다.
    # 교재는 Adam(weight_decay=1e-2)을 썼고, 여기서는 감쇠를 분리한 AdamW를 쓴다.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    results[name] = fit(model, train_loader, test_loader, criterion, optimizer, device, EPOCHS)

torch.save(model.state_dict(), PATH)  # 마지막으로 학습한 모델(사전 학습에서 출발한 것)을 저장

# %%
print(f"\n결과 ({EPOCHS} 에폭)")
for name, history in results.items():
    accs = ", ".join(f"{acc:.1f}" for acc in history["test_acc"])
    print(f"  {name:<18} 에폭별 평가 정확도(%): {accs}")

# %%
# 저장한 가중치를 불러올 때는 구조만 만들면 되므로 weights=None 으로 둔다.
restored = make_resnet18(num_classes=10, weights=None, small_input=False)
restored.load_state_dict(torch.load(PATH, weights_only=True))
print(f"\n저장한 가중치를 다시 불러왔다: {PATH.name}")

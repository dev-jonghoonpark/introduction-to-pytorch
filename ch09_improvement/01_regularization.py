"""9.1 과적합을 줄이는 정규화 기법 모음 (9.1.1, 9.1.3, 9.1.4, 9.1.5)

데이터 증식(transforms), L2 정규화(weight_decay), 드롭아웃, 배치 정규화를 각각 짧게 확인한다.
학습은 하지 않고, 각 기법이 텐서에 실제로 무슨 일을 하는지와
train()/eval() 모드에 따라 드롭아웃·배치 정규화의 동작이 어떻게 달라지는지를 출력으로 본다.

실행: uv run python ch09_improvement/01_regularization.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from ptintro import DATA_DIR, save_fig, set_seed

set_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# %%
# ── 9.1.1 데이터 증식 ─────────────────────────────────────────────────────────
# 학습할 때마다 이미지를 무작위로 조금씩 바꿔서, 같은 사진을 그대로 외우지 못하게 한다.
# 교재는 transforms(v1)와 RandomRotation(resample=...)을 썼는데, 지금은 transforms.v2와
# interpolation=InterpolationMode.BILINEAR 를 쓴다.
augment = v2.Compose(
    [
        v2.ToImage(),  # PIL → 텐서 이미지(uint8)
        v2.RandomCrop(200),
        v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(10, interpolation=v2.InterpolationMode.BILINEAR),
        v2.ToDtype(torch.float32, scale=True),  # [0, 255] uint8 → [0, 1] float
    ]
)

image = Image.open(DATA_DIR / "imgA.jpg").convert("RGB").resize((256, 256))
samples = [augment(image) for _ in range(5)]
print("[데이터 증식]")
print(f"  원본 크기 {image.size} → 증식 결과 {tuple(samples[0].shape)}, dtype {samples[0].dtype}")
print(f"  같은 이미지를 두 번 넣어도 결과가 다르다: {not torch.equal(samples[0], samples[1])}")

fig, axes = plt.subplots(1, 6, figsize=(15, 3))
axes[0].imshow(image)
axes[0].set_title("original")
for ax, sample in zip(axes[1:], samples):
    ax.imshow(sample.permute(1, 2, 0).numpy())
    ax.set_title("augmented")
for ax in axes:
    ax.axis("off")
save_fig("ch09", "01_augmentation")

# %%
# ── 9.1.3 L2 정규화 ───────────────────────────────────────────────────────────
# 옵티마이저의 weight_decay=λ 는 기울기에 λ·w 를 더한다.
# SGD에서는 손실에 (λ/2)·‖w‖² 를 직접 더한 것과 똑같다. 한 스텝 돌려서 확인한다.
lam, lr = 1e-2, 0.1
x, y = torch.randn(16, 5), torch.randn(16, 1)

model_a = nn.Linear(5, 1)
model_b = nn.Linear(5, 1)
model_b.load_state_dict(model_a.state_dict())

# (a) weight_decay 사용
opt_a = torch.optim.SGD(model_a.parameters(), lr=lr, weight_decay=lam)
nn.functional.mse_loss(model_a(x), y).backward()
opt_a.step()

# (b) 손실에 L2 항을 직접 더함
opt_b = torch.optim.SGD(model_b.parameters(), lr=lr)
l2 = sum(p.pow(2).sum() for p in model_b.parameters())
(nn.functional.mse_loss(model_b(x), y) + lam / 2 * l2).backward()
opt_b.step()

print("\n[L2 정규화]")
print(f"  weight_decay 로 갱신한 가중치: {model_a.weight.detach().flatten()}")
print(f"  손실에 L2 항을 더해 갱신한 가중치: {model_b.weight.detach().flatten()}")
print(f"  두 결과가 같다: {torch.allclose(model_a.weight, model_b.weight, atol=1e-6)}")
# 참고: Adam의 weight_decay 는 위와 같은 L2 방식이라 적응적 학습률과 섞인다.
# 감쇠를 기울기와 분리해 적용하는 AdamW가 지금은 더 널리 쓰인다.
# 편향과 정규화 층까지 감쇠할 필요는 없어서, 파라미터 그룹을 나눠 가중치에만 줄 수도 있다.
decay = [p for n, p in model_a.named_parameters() if n.endswith("weight")]
no_decay = [p for n, p in model_a.named_parameters() if not n.endswith("weight")]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 1e-2}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3
)
print(f"  파라미터 그룹별 weight_decay: {[g['weight_decay'] for g in optimizer.param_groups]}")

# %%
# ── 9.1.4 드롭아웃 ────────────────────────────────────────────────────────────
# 학습 모드: 확률 p로 값을 0으로 만들고, 남은 값은 1/(1-p)배 해서 기댓값을 유지한다.
# 평가 모드: 아무것도 하지 않는다.
dropout = nn.Dropout(p=0.5)
ones = torch.ones(10)

dropout.train()
print("\n[드롭아웃] p=0.5, 입력은 1이 10개")
print(f"  train(): {dropout(ones)}  ← 일부는 0, 나머지는 1/(1-0.5)=2")
print(f"  train(): {dropout(ones)}  ← 호출할 때마다 꺼지는 위치가 바뀐다")
dropout.eval()
print(f"  eval() : {dropout(ones)}  ← 입력 그대로")

# %%
# ── 9.1.5 배치 정규화 ─────────────────────────────────────────────────────────
# 학습 모드: 지금 들어온 배치의 평균/분산으로 정규화하고, 그 값을 이동 평균(running_*)에 누적한다.
# 평가 모드: 배치 통계를 보지 않고 누적해 둔 running_mean/running_var 로 정규화한다.
bn = nn.BatchNorm1d(3)
batch = torch.randn(64, 3) * 5 + 10  # 평균 10, 표준편차 5인 데이터

print("\n[배치 정규화] 입력: 평균 10, 표준편차 5")
print(f"  초기 running_mean {bn.running_mean}, running_var {bn.running_var}")

bn.train()
out = bn(batch)
print(f"  train() 출력의 평균 {out.mean(0).detach()}, 표준편차 {out.std(0).detach()}")
print(f"  한 번 통과한 뒤 running_mean {bn.running_mean}  ← momentum=0.1 만큼만 이동")

bn.eval()
out = bn(batch)
print(f"  eval()  출력의 평균 {out.mean(0).detach()}  ← 누적 통계가 아직 부정확해서 0이 아니다")

bn.train()
with torch.no_grad():
    for _ in range(200):  # 학습이 진행되면 running 통계가 데이터의 실제 통계에 수렴한다
        bn(torch.randn(64, 3) * 5 + 10)
bn.eval()
running_mean_before = bn.running_mean.clone()
out = bn(batch)
print(f"  200배치 뒤 running_mean {bn.running_mean}")
print(f"  eval()  출력의 평균 {out.mean(0).detach()}, 표준편차 {out.std(0).detach()}")
unchanged = torch.equal(running_mean_before, bn.running_mean)
print(f"  eval()에서는 배치를 통과시켜도 running 통계가 변하지 않는다: {unchanged}")


# %%
# ── 드롭아웃 + 배치 정규화를 넣은 CNN ─────────────────────────────────────────
# 교재의 CIFAR-10용 CNN. 합성곱 뒤에 BatchNorm2d, 분류기 중간에 Dropout을 넣었다.
# (교재는 Flatten 크기를 512로 적었지만 32x32 입력에서는 16*5*5=400이다.)
class CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 6, 5),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Dropout(0.5),  # 비활성화할 노드의 비율
            nn.Linear(120, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.feature_extraction(x))


net = CNN()
images = torch.randn(8, 3, 32, 32)

print("\n[CNN] 같은 입력을 두 번 넣었을 때 출력이 같은가")
net.train()
with torch.no_grad():
    same_train = torch.allclose(net(images), net(images))
print(f"  train(): {same_train}  ← 드롭아웃이 매번 다른 노드를 끈다")

net.eval()
with torch.inference_mode():
    same_eval = torch.allclose(net(images), net(images))
    one = net(images[:1])  # eval()에서는 배치 통계를 쓰지 않으므로 1장만 넣어도 된다
    same_single = torch.allclose(one, net(images)[:1], atol=1e-5)
print(f"  eval() : {same_eval}  ← 평가·추론 전에 model.eval()을 꼭 불러야 하는 이유")
print(f"  eval()에서는 1장만 넣어도 배치로 넣었을 때와 결과가 같다: {same_single}")

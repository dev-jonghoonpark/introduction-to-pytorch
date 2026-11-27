import torch
from gan import (
    Discriminator,
    Generator,
    discriminator_step,
    generator_step,
    make_loader,
    sample_noise,
)
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

real, _ = next(iter(make_loader()))
generator = Generator().to(device)
discriminator = Discriminator().to(device)
g_optim = torch.optim.Adam(generator.parameters(), lr=2e-4)  # 생성자의 파라미터만 맡긴다
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4)  # 판별자의 파라미터만 맡긴다
criterion = nn.BCEWithLogitsLoss()


def grad_norm(model):
    """모델 파라미터에 쌓인 기울기의 크기. 기울기가 하나도 없으면 None."""
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    return None if not grads else torch.cat([g.flatten() for g in grads]).norm().item()


def snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def max_change(model, before):
    return max((p - b).abs().max().item() for p, b in zip(model.parameters(), before))


@torch.no_grad()
def fake_probability(noise):
    """판별자가 가짜에 준 '진짜일 확률'의 평균 (Dropout을 끄고 잰다)"""
    discriminator.eval()
    p = discriminator(generator(noise)).sigmoid().mean().item()
    discriminator.train()
    return p


print("1) 생성자의 라벨은 1이다")
fake = generator(sample_noise(real.size(0), device))
with torch.no_grad():
    pred = discriminator(fake)
    as_fake = criterion(pred, torch.zeros_like(pred)).item()
    as_real = criterion(pred, torch.ones_like(pred)).item()
print(f"   가짜에 준 확률의 평균: {pred.sigmoid().mean():.3f}")
print(
    f"   같은 예측을 라벨 0과 비교한 손실: {as_fake:.4f}  ← 판별자가 줄이려는 값 (가짜를 가짜라고)"
)
print(
    f"   같은 예측을 라벨 1과 비교한 손실: {as_real:.4f}  ← 생성자가 줄이려는 값 (가짜를 진짜라고)"
)
print("   → 생성자의 손실은 '판별자가 내 그림에 준 확률'이 1에 가까울수록 작아진다")
print()

print("2) 생성자 한 걸음: generator_step(...)")
d_before, g_before = snapshot(discriminator), snapshot(generator)
generator_step(discriminator, g_optim, criterion, fake)
print(
    f"   생성자 .grad 크기: {grad_norm(generator):.4f}   가중치 변화의 최댓값: {max_change(generator, g_before):.6f}"
)
print(
    f"   판별자 .grad 크기: {grad_norm(discriminator):.4f}   가중치 변화의 최댓값: {max_change(discriminator, d_before):.6f}"
)
print("   → 기울기는 판별자를 거쳐 생성자까지 갔다. 그래서 판별자에도 .grad가 쌓였다")
print("   → 하지만 g_optim.step() 은 생성자 파라미터만 고친다. 판별자 가중치는 그대로다")
print()

print("3) 판별자에 남은 기울기는 다음 판별자 걸음에서 지워진다")
print(f"   지금 판별자 .grad 크기  : {grad_norm(discriminator):.4f}")
d_optim.zero_grad()  # discriminator_step 안에서 backward() 직전에 부르는 줄
print(f"   d_optim.zero_grad() 뒤: {grad_norm(discriminator)}")
print()

print("4) 판별자는 가만히 두고 생성자만 100걸음 학습")
noise = sample_noise(real.size(0), device)
print("   걸음   손실     가짜에 준 확률")
print(f"    {0:3d}     -          {fake_probability(noise):.3f}")
for step in range(1, 101):
    loss = generator_step(discriminator, g_optim, criterion, generator(noise))
    if step in (1, 10, 30, 60, 100):
        print(f"    {step:3d}   {loss:.4f}       {fake_probability(noise):.3f}")
print(f"   → 그동안 판별자 가중치 변화의 최댓값: {max_change(discriminator, d_before):.6f}")
with torch.no_grad():
    after = generator(noise)
print(
    f"   → 가짜에 준 확률이 올랐다. 그런데 생성자 출력에서 절댓값이 0.9를 넘는 픽셀이 {(after.abs() > 0.9).float().mean():.1%}다"
)
print(
    "     이 판별자는 진짜 그림을 본 적이 없다. 생성자는 옷을 그린 것이 아니라 이 판별자가 점수를 더 주는 쪽으로 갔을 뿐이다"
)
print()

print("5) 한 배치에서 두 걸음을 이어서: fake를 한 번 만들어 두 번 쓴다")
fake = generator(sample_noise(real.size(0), device))
d_loss = discriminator_step(discriminator, d_optim, criterion, real, fake)  # 안에서 fake.detach()
g_loss = generator_step(discriminator, g_optim, criterion, fake)  # detach 없이 그대로
print(f"   판별자 손실 {d_loss:.4f} → 생성자 손실 {g_loss:.4f}  (오류 없이 끝난다)")
print("   → 판별자 걸음이 detach한 사본으로만 역전파했기 때문에 fake의 계산 그래프가 남아 있다")

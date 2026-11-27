import torch
from gan import Discriminator, Generator, discriminator_step, make_loader, sample_noise
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다
device = torch.device("cpu")

real, _ = next(iter(make_loader()))
generator = Generator().to(device)
discriminator = Discriminator().to(device)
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
def probabilities(real, fake):
    """판별자가 진짜/가짜에 준 '진짜일 확률'의 평균 (Dropout을 끄고 잰다)"""
    discriminator.eval()
    p_real, p_fake = discriminator(real).sigmoid().mean(), discriminator(fake).sigmoid().mean()
    discriminator.train()
    return p_real.item(), p_fake.item()


print("1) 판별자 한 걸음: discriminator_step(...)")
fake = generator(sample_noise(real.size(0), device))  # 생성자의 계산 그래프가 붙어 있다
d_before, g_before = snapshot(discriminator), snapshot(generator)
loss = discriminator_step(discriminator, d_optim, criterion, real, fake)
print(f"   손실 = 진짜를 1로 맞히는 손실 + 가짜를 0으로 맞히는 손실 = {loss:.4f}")
print(
    f"   (아무것도 모르고 둘 다 확률 0.5라고 답하면 2 × ln 2 = {2 * torch.log(torch.tensor(2.0)):.4f})"
)
print()

print("2) 그 한 걸음에서 기울기는 어디까지 흘렀나")
print(
    f"   판별자 .grad 크기: {grad_norm(discriminator):.4f}   가중치 변화의 최댓값: {max_change(discriminator, d_before):.6f}"
)
print(
    f"   생성자 .grad 크기: {grad_norm(generator)}     가중치 변화의 최댓값: {max_change(generator, g_before):.6f}"
)
print("   → 생성자 파라미터의 .grad는 None이다. fake.detach() 에서 역전파가 멈췄다")
print()

print("3) detach()를 빼면 어떻게 되나 (같은 계산을 detach 없이 해 본다)")
fake = generator(sample_noise(real.size(0), device))
pred_real, pred_fake = discriminator(real), discriminator(fake)  # ← detach 없음
loss = criterion(pred_real, torch.ones_like(pred_real)) + criterion(
    pred_fake, torch.zeros_like(pred_fake)
)
d_optim.zero_grad()
loss.backward()
print(f"   생성자 .grad 크기: {grad_norm(generator):.4f}  ← 쓰지도 않을 생성자 기울기까지 계산했다")
print("   그리고 이 backward()가 생성자 쪽 계산 그래프를 비워 버린다.")
print("   같은 fake로 생성자를 학습하려고 역전파를 한 번 더 하면:")
try:
    criterion(discriminator(fake), torch.ones_like(pred_fake)).backward()
except RuntimeError as e:
    print(f"   RuntimeError: {str(e).split(' (')[0]}")
generator.zero_grad()
print()

print("4) 새 판별자를 같은 배치로 50걸음 학습 (생성자는 그대로 둔다)")
discriminator = Discriminator().to(device)
d_optim = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
fake = generator(sample_noise(real.size(0), device))
p_real, p_fake = probabilities(real, fake)
print("   걸음   손실     진짜에 준 확률   가짜에 준 확률")
print(f"    {0:3d}     -          {p_real:.3f}           {p_fake:.3f}")
for step in range(1, 51):
    loss = discriminator_step(discriminator, d_optim, criterion, real, fake)
    if step in (1, 5, 10, 20, 50):
        p_real, p_fake = probabilities(real, fake)
        print(f"    {step:3d}   {loss:.4f}       {p_real:.3f}           {p_fake:.3f}")
print("   → 손실이 줄면서 진짜에 준 확률은 1로, 가짜에 준 확률은 0으로 벌어진다")
print(f"   → 그동안 생성자 가중치 변화의 최댓값: {max_change(generator, g_before):.6f}")

import torch
from gan import Discriminator, Generator, sample_noise
from torch import nn

torch.manual_seed(0)
device = torch.device("cpu")

generator = Generator().to(device)
discriminator = Discriminator().to(device)
fake = generator(sample_noise(4, device))

print("1) 그림을 넣으면 숫자 하나가 나온다")
discriminator.eval()  # Dropout을 끈다
logits = discriminator(fake)
print(f"   입력 {tuple(fake.shape)}  →  출력 {tuple(logits.shape)}  ← 그림 한 장에 숫자 하나")
print("   출력(로짓)      :", " ".join(f"{v:+.4f}" for v in logits.flatten().tolist()))
print("   sigmoid를 거치면:", " ".join(f"{v:.4f} " for v in logits.sigmoid().flatten().tolist()))
print("   → 로짓은 범위 제한이 없는 실수다. sigmoid를 거쳐야 '진짜일 확률'이 된다")
print("   → 학습 전이라 로짓이 0 근처, 확률로는 0.5 근처다. 아무것도 모른다는 뜻이다")
n_params = sum(p.numel() for p in discriminator.parameters())
print(f"   파라미터 수: {n_params:,}")
print()

print("2) Dropout: 학습 모드에서는 부를 때마다 답이 달라진다")
discriminator.train()
a, b = discriminator(fake), discriminator(fake)
print("   train() 첫 번째:", " ".join(f"{v:+.4f}" for v in a.flatten().tolist()))
print("   train() 두 번째:", " ".join(f"{v:+.4f}" for v in b.flatten().tolist()))
discriminator.eval()
a, b = discriminator(fake), discriminator(fake)
print("   eval()  첫 번째:", " ".join(f"{v:+.4f}" for v in a.flatten().tolist()))
print("   eval()  두 번째:", " ".join(f"{v:+.4f}" for v in b.flatten().tolist()))
print()

print("3) 왜 Sigmoid를 모델에 넣지 않는가")
print("   상황: 가짜 그림(정답 0)에 판별자가 '진짜'라고 확신하는 로짓을 냈다")
print("   (손실의 참값은 로짓이 클수록 로짓과 거의 같아진다)")
print()
print("   로짓   sigmoid(로짓)   Sigmoid+BCELoss  기울기    BCEWithLogitsLoss  기울기")
target = torch.zeros(1)
for value in (0.0, 5.0, 10.0, 20.0, 40.0):
    x1 = torch.tensor([value], requires_grad=True)
    loss1 = nn.BCELoss()(torch.sigmoid(x1), target)
    loss1.backward()
    x2 = torch.tensor([value], requires_grad=True)
    loss2 = nn.BCEWithLogitsLoss()(x2, target)
    loss2.backward()
    print(
        f"   {value:4.0f}   {torch.sigmoid(x1).item():.10f}   {loss1.item():13.4f}  {x1.grad.item():6.3f}"
        f"   {loss2.item():15.4f}  {x2.grad.item():6.3f}"
    )
print()
print(
    "   → 로짓 20부터 sigmoid 결과가 float32에서 정확히 1.0이 된다. 1 - 1.0 = 0 이라 log를 구할 수 없고,"
)
print("     BCELoss는 100이라는 상한값을 대신 내놓는다. 기울기는 0이 되어 판별자가 고쳐지지 않는다")
print("   → BCEWithLogitsLoss는 로짓에서 바로 계산하므로 손실 20, 40과 기울기 1이 그대로 나온다")

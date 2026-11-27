import torch
from deep_kmeans import LATENT_SIZE, Encoder, load_data

torch.manual_seed(0)
device = torch.device("cpu")
_, test_x, _ = load_data(device)

encoder = Encoder(LATENT_SIZE)
x = test_x[:4]

print("1) 층을 하나씩 지나며 모양이 어떻게 바뀌나 (이미지 4장)")
print(f"   {'x':<24}{tuple(x.shape)}  ← 입력")
h = x
with torch.no_grad():
    for layer in encoder.net:
        h = layer(h)
        if not isinstance(layer, torch.nn.ReLU):
            print(f"   {type(layer).__name__:<24}{tuple(h.shape)}")
print(
    "   → 28×28 한 장이 4×4 크기의 특징 맵 64장(=1024개 숫자)이 되고, 마지막 Linear가 10개로 줄인다"
)
print()

print("2) 합성곱 출력 크기 = (입력 - 커널) // stride + 1")
for name, size, kernel, stride in [("conv1", 28, 3, 2), ("conv2", 13, 3, 2), ("conv3", 6, 3, 1)]:
    print(f"   {name}: ({size} - {kernel}) // {stride} + 1 = {(size - kernel) // stride + 1}")
print()

print("3) 파라미터 수")
for name, p in encoder.named_parameters():
    print(f"   {name:<14}{tuple(p.shape)!s:<18}{p.numel():>7,}")
print(f"   → 합계 {sum(p.numel() for p in encoder.parameters()):,}개")
print()

print("4) 잠재 변수: 이미지 한 장이 숫자 10개가 된다 (아직 학습 전이라 값에 의미는 없다)")
with torch.no_grad():
    z = encoder(x)
print(f"   encoder(x) : {tuple(z.shape)}  ← (배치, LATENT_SIZE={LATENT_SIZE})")
for i, row in enumerate(z):
    print(f"   z[{i}] = [{' '.join(f'{v:5.3f}' for v in row.tolist())}]")
print(f"   최솟값 {z.min().item():.3f}  ← 마지막 ReLU 때문에 음수가 없다")
print(f"   784개 픽셀 → {LATENT_SIZE}개 숫자: {784 / LATENT_SIZE:.1f}분의 1로 압축")

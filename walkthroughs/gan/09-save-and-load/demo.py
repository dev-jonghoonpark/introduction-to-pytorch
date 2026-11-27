import torch
from gan import (
    DISCRIMINATOR_PATH,
    GENERATOR_PATH,
    Discriminator,
    Generator,
    load_generator,
    sample_noise,
    save_models,
)

from ptintro import ROOT, set_seed

set_seed(42)
device = torch.device("cpu")

generator = Generator().to(device)
discriminator = Discriminator().to(device)
noise = sample_noise(4, device)
print("※ 저장과 불러오기만 확인하므로 학습하지 않은 모델을 그대로 저장한다")
print()

print("1) save_models(generator, discriminator)")
save_models(generator, discriminator)
for path in (GENERATOR_PATH, DISCRIMINATOR_PATH):
    print(f"   {path.relative_to(ROOT)!s:<40} {path.stat().st_size / 1e6:.1f} MB")
print()

print("2) 파일에 든 것: 이름표가 붙은 텐서들 (state_dict)")
state = torch.load(GENERATOR_PATH, map_location=device, weights_only=True)
print(f"   자료형 {type(state).__name__}, 항목 {len(state)}개")
for name, tensor in state.items():
    print(f"     {name:<14} {tuple(tensor.shape)}")
n_values = sum(t.numel() for t in state.values())
print(
    f"   숫자 {n_values:,}개 × 4바이트(float32) = {n_values * 4 / 1e6:.1f} MB  ← 파일 크기와 맞는다"
)
print("   → 층의 종류나 순서 같은 '구조'는 들어 있지 않다. 구조는 Generator 클래스가 갖고 있다")
print()

print("3) load_generator(device): 새 생성자를 만들고 저장한 숫자를 채운다")
loaded = load_generator(device)
print(f"   원래 객체와 같은 객체인가: {loaded is generator}")
with torch.no_grad():
    diff_loaded = (generator(noise) - loaded(noise)).abs().max().item()
    diff_fresh = (generator(noise) - Generator()(noise)).abs().max().item()
print("   같은 잡음을 넣었을 때 출력 차이의 최댓값")
print(f"     저장했던 생성자 vs 불러온 생성자        : {diff_loaded:.6f}  ← 똑같은 그림을 낸다")
print(
    f"     저장했던 생성자 vs 새로 만든 Generator(): {diff_fresh:.6f}  ← 가중치가 달라 그림도 다르다"
)
print()

print("4) 구조가 맞지 않는 모델에는 들어가지 않는다")
try:
    Discriminator().load_state_dict(state)  # 생성자의 가중치를 판별자에 넣어 본다
except RuntimeError as e:
    lines = str(e).splitlines()
    print(f"   RuntimeError: {lines[0]}")
    print(f"   {lines[1].strip()}")
    print(f"   ... (모두 {len(lines) - 1}줄)")
result = Discriminator().load_state_dict(torch.load(DISCRIMINATOR_PATH, weights_only=True))
print(f"   판별자 파일을 판별자에 넣으면: {result}")

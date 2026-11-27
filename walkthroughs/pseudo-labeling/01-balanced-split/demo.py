import torch
from pseudo_labeling import balanced_split, to_tensor
from torchvision import datasets

from ptintro import DATA_DIR

torch.manual_seed(0)

mnist = datasets.MNIST(DATA_DIR, train=True, download=True)
images, targets = mnist.data, mnist.targets

print("1) MNIST 학습 데이터 원본")
print(f"   이미지 {tuple(images.shape)} {images.dtype}, 값 범위 {images.min().item()}~{images.max().item()}")
print(f"   라벨   {tuple(targets.shape)} {targets.dtype}")
print(f"   클래스별 장수 (0~9): {torch.bincount(targets).tolist()}")
print()

print("2) to_tensor: 모델에 넣을 모양으로 바꾼다")
x = to_tensor(images[:5])
print(f"   {tuple(images[:5].shape)} {images.dtype}  →  {tuple(x.shape)} {x.dtype}, 값 범위 {x.min().item():.1f}~{x.max().item():.1f}")
print("   ← 채널 축(1)이 생겼고 0~255가 0~1이 됐다")
print()

print("3) 그냥 아무렇게나 200장을 뽑으면 (5번 반복)")
for trial in range(5):
    random_idx = torch.randperm(len(targets))[:200]
    counts = torch.bincount(targets[random_idx], minlength=10).tolist()
    print(f"   클래스별 장수: {counts}  ← 최소 {min(counts)}장, 최대 {max(counts)}장")
print()

print("4) balanced_split(targets, 20): 클래스마다 20장씩")
picked, rest = balanced_split(targets, 20)
print(f"   뽑은 인덱스 {tuple(picked.shape)}, 나머지 인덱스 {tuple(rest.shape)}")
print(f"   뽑은 것의 클래스별 장수: {torch.bincount(targets[picked]).tolist()}")
print(f"   뽑은 인덱스 앞 5개: {picked[:5].tolist()}  ← 숫자 0인 이미지들의 위치")
print()

print("5) 뽑은 것과 나머지는 겹치지 않고, 합치면 전체다")
both = torch.cat([picked, rest])
print(f"   {len(picked):,} + {len(rest):,} = {len(both):,}장, 서로 다른 인덱스 {len(both.unique()):,}개")
print()

print("6) 한 번 더 부르면 다른 200장이 뽑힌다 (torch.randperm 이 무작위라서)")
picked2, _ = balanced_split(targets, 20)
same = len(set(picked.tolist()) & set(picked2.tolist()))
print(f"   두 번의 결과에서 겹치는 인덱스: {same}개 / 200개")
print("   → 같은 200장으로 실험하려면 부르기 전에 시드를 고정해야 한다")

"""6.1 합성곱 연산과 풀링 연산

nn.Conv2d와 nn.MaxPool2d에 텐서를 직접 넣어 보며 다음을 확인한다.
- 커널 크기/스트라이드/패딩에 따라 출력 크기가 어떻게 바뀌는지 (출력 크기 공식 검증)
- 커널이 실제로 하는 일: 에지 검출 커널을 이미지에 적용
- 완전 연결 층(MLP)과 비교했을 때 파라미터 수가 얼마나 적은지

실행: uv run python ch06_cnn/01_conv_pool_basics.py
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from ptintro import DATA_DIR, save_fig, set_seed

CHAPTER = "ch06"
set_seed(0)

# %%
# 1) 합성곱 층의 입출력 크기
# 입력은 (배치, 채널, 높이, 너비) 4차원 텐서다.
x = torch.randn(1, 3, 32, 32)
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3)
print(f"입력 {tuple(x.shape)} → Conv2d(3, 16, 3) → 출력 {tuple(conv(x).shape)}")
# 가중치는 (출력 채널, 입력 채널, 커널 높이, 커널 너비). 출력 채널 수만큼 커널(필터)이 있다.
print(f"가중치 크기 {tuple(conv.weight.shape)}, 편향 크기 {tuple(conv.bias.shape)}")


# %%
# 2) 출력 크기 공식: O = floor((I + 2P - K) / S) + 1
def conv_out_size(i: int, k: int, s: int = 1, p: int = 0) -> int:
    return (i + 2 * p - k) // s + 1


print("\n[커널 K / 스트라이드 S / 패딩 P 에 따른 출력 크기 (입력 32x32)]")
print(f"{'K':>3} {'S':>3} {'P':>3} | {'공식':>4} | 실제 출력")
for k, s, p in [(3, 1, 0), (3, 1, 1), (5, 1, 0), (5, 1, 2), (3, 2, 1), (7, 2, 3), (1, 1, 0)]:
    out = nn.Conv2d(3, 16, kernel_size=k, stride=s, padding=p)(x)
    expected = conv_out_size(32, k, s, p)
    assert out.shape[-1] == expected  # 공식과 실제 출력이 같은지 검증
    print(f"{k:>3} {s:>3} {p:>3} | {expected:>4} | {tuple(out.shape)}")

# padding="same" 은 스트라이드가 1일 때 입력과 같은 크기가 되도록 패딩을 알아서 정해 준다.
same = nn.Conv2d(3, 16, kernel_size=5, padding="same")(x)
print(f"padding='same' (K=5) → {tuple(same.shape)}")

# %%
# 3) 풀링 층: 학습할 가중치 없이 영역의 최댓값(또는 평균)만 남겨 크기를 줄인다.
a = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
print("\n[풀링 입력 4x4]")
print(a[0, 0])
print("MaxPool2d(2):")
print(nn.MaxPool2d(2)(a)[0, 0])
print("AvgPool2d(2):")
print(nn.AvgPool2d(2)(a)[0, 0])

# 풀링도 같은 공식을 따른다. MaxPool2d(K)의 스트라이드 기본값은 K다.
feat = torch.randn(1, 16, 32, 32)
for k, s in [(2, 2), (3, 2), (3, 1)]:
    out = nn.MaxPool2d(kernel_size=k, stride=s)(feat)
    assert out.shape[-1] == conv_out_size(32, k, s)
    print(f"MaxPool2d(K={k}, S={s}): {tuple(feat.shape)} → {tuple(out.shape)}")

# 채널 수는 풀링으로 바뀌지 않는다. 채널별 특징 맵 전체를 값 하나로 줄이면 전역 평균 풀링(GAP)이다.
print(f"AdaptiveAvgPool2d(1): {tuple(feat.shape)} → {tuple(nn.AdaptiveAvgPool2d(1)(feat).shape)}")

# %%
# 4) 합성곱 연산을 손으로 계산해 보기
# 5x5 입력에 3x3 커널을 스트라이드 1로 움직이며, 겹친 부분을 원소별로 곱해 더한다.
img = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
kernel = torch.tensor([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]]).reshape(1, 1, 3, 3)
out = F.conv2d(img, kernel)
manual = (img[0, 0, 0:3, 0:3] * kernel[0, 0]).sum()  # 왼쪽 위 3x3 영역만 직접 계산
print(f"\nF.conv2d 결과의 (0, 0) = {out[0, 0, 0, 0].item()}, 직접 계산 = {manual.item()}")

# %%
# 5) 에지 검출 커널을 실제 이미지에 적용
# 커널 값에 따라 어떤 특징을 뽑을지가 정해진다. CNN은 이 커널 값을 데이터에서 학습한다.
pil = Image.open(DATA_DIR / "imgB.jpg").convert("L").resize((360, 360))
gray = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)[None, None]  # (1, 1, H, W)

sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])  # 세로 방향 에지
sobel_y = sobel_x.T  # 가로 방향 에지
kernels = torch.stack([sobel_x, sobel_y]).unsqueeze(1)  # (출력 채널 2, 입력 채널 1, 3, 3)

edges = F.conv2d(gray, kernels, padding=1)  # 커널 2개 → 출력 채널 2개
magnitude = edges.pow(2).sum(dim=1).sqrt()  # 두 방향을 합친 에지 세기
pooled = F.max_pool2d(magnitude[None], kernel_size=4)[0]  # 4x4 최대 풀링 후에도 윤곽은 남는다
print(
    f"\n이미지 {tuple(gray.shape)} → 소벨 필터 2개 → {tuple(edges.shape)} → 풀링 {tuple(pooled.shape)}"
)

# 그림 제목은 한글 글꼴 설정 없이도 깨지지 않게 영어로 적는다.
panels = [
    ("Grayscale input", gray[0, 0]),
    ("Sobel X (vertical edges)", edges[0, 0].abs()),
    ("Sobel Y (horizontal edges)", edges[0, 1].abs()),
    ("Edge magnitude", magnitude[0]),
    ("Edge magnitude + MaxPool(4)", pooled[0]),
]
fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
for ax, (title, image) in zip(axes, panels):
    ax.imshow(image.numpy(), cmap="gray")
    ax.set_title(f"{title}\n{tuple(image.shape)}")
    ax.axis("off")
plt.tight_layout()
save_fig(CHAPTER, "edge_detection")


# %%
# 6) MLP와 파라미터 수 비교
# 완전 연결 층은 모든 픽셀을 모든 노드에 연결하지만, 합성곱 층은 작은 커널을 위치마다 공유한다.
def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


fc = nn.Linear(3 * 32 * 32, 64 * 32 * 32)  # 32x32x3 입력 → 같은 크기(64채널 32x32)의 출력
cv = nn.Conv2d(3, 64, kernel_size=3, padding=1)
print("\n[3x32x32 입력을 64x32x32 출력으로 바꾸는 층 하나의 파라미터 수]")
print(f"Linear : {count_params(fc):>13,}  (입력 3,072 x 출력 65,536 + 편향)")
print(f"Conv2d : {count_params(cv):>13,}  (커널 3x3 x 입력 3채널 x 출력 64채널 + 편향)")

# 합성곱 층의 파라미터 수는 입력 이미지 크기와 무관하다.
for size in (32, 224):
    out = cv(torch.randn(1, 3, size, size))
    print(
        f"입력 {size}x{size} → 출력 {tuple(out.shape)}, 파라미터 수는 그대로 {count_params(cv):,}"
    )

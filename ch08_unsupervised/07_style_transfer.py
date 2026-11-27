"""8.5 이미지 스타일 변이 (Neural Style Transfer)

사전 학습된 VGG19의 특징 맵을 이용해 콘텐츠 이미지의 형태에 스타일 이미지의 화풍을 입힌다.
모델의 가중치는 고정하고, 이미지의 픽셀 자체를 최적화 대상으로 삼는다는 점이 핵심이다.
- 콘텐츠 손실: 특징 맵끼리의 MSE
- 스타일 손실: 특징 맵의 그람 행렬(채널 간 상관관계)끼리의 MSE

실행: uv run python ch08_unsupervised/07_style_transfer.py
(처음 실행할 때 VGG19 가중치 약 550MB를 내려받는다)
"""

# %%
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models import VGG19_Weights, vgg19
from torchvision.transforms import v2
from torchvision.transforms.v2.functional import to_pil_image

from ptintro import DATA_DIR, QUICK, get_device, output_dir, save_fig, set_seed

set_seed(42)
device = get_device()
print(f"사용 장치: {device}")

# QUICK 모드에서는 이미지 크기와 반복 횟수를 크게 줄인다
IMAGE_SIZE = 128 if QUICK else 256
NUM_STEPS = 20 if QUICK else 300
STYLE_WEIGHT = 1e5
CONTENT_WEIGHT = 1.0


# %%
def load_image(path) -> torch.Tensor:
    """이미지를 읽어 (1, 3, H, W), 0~1 범위의 텐서로 만든다."""
    loader = v2.Compose(
        [v2.ToImage(), v2.Resize(IMAGE_SIZE), v2.ToDtype(torch.float32, scale=True)]
    )
    image = loader(Image.open(path).convert("RGB")).unsqueeze(0)
    # v2.ToImage()는 (H, W, C) 메모리를 축만 바꿔 보여주는 비연속 텐서를 돌려준다.
    # 합성곱에 넣기 전에 (C, H, W) 순서로 메모리를 다시 정렬해 둔다.
    return image.contiguous().to(device)


style_img = load_image(DATA_DIR / "imgA.jpg")
content_img = load_image(DATA_DIR / "imgB.jpg")
print(f"스타일 이미지 {tuple(style_img.shape)}, 콘텐츠 이미지 {tuple(content_img.shape)}")


# %%
class VGGFeatures(nn.Module):
    """VGG19 앞부분에서 지정한 합성곱 층의 출력(특징 맵)을 꺼내 준다."""

    # ImageNet 사전 학습 모델이 기대하는 입력 정규화 값
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, num_convs: int = 5):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features
        layers, n_conv = [], 0
        for layer in vgg:
            if isinstance(layer, nn.Conv2d):
                n_conv += 1
            elif isinstance(layer, nn.ReLU):
                # inplace 연산은 꺼내 둔 특징 맵을 덮어쓰므로 새 ReLU로 바꾼다
                layer = nn.ReLU(inplace=False)
            layers.append(layer)
            if n_conv == num_convs:  # 필요한 마지막 합성곱 층까지만 쓴다
                break
        self.layers = nn.Sequential(*layers)
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1))
        # 모델은 특징 추출기로만 쓰므로 가중치를 고정한다
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        """{'conv_1': 특징 맵, 'conv_2': ..., ...} 을 돌려준다."""
        x = (x - self.mean) / self.std
        features, n_conv = {}, 0
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                n_conv += 1
                features[f"conv_{n_conv}"] = x
        return features


def gram_matrix(feature: torch.Tensor) -> torch.Tensor:
    """특징 맵 (B, C, H, W)의 채널 간 상관관계 (B, C, C). 위치 정보는 사라지고 질감만 남는다."""
    b, c, h, w = feature.shape
    flat = feature.view(b, c, h * w)
    return flat @ flat.transpose(1, 2) / (c * h * w)


CONTENT_LAYERS = ["conv_4"]
STYLE_LAYERS = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]

extractor = VGGFeatures(num_convs=5).to(device)

# 목표값은 한 번만 계산해 둔다(기울기가 필요 없다)
with torch.no_grad():
    content_targets = {k: v for k, v in extractor(content_img).items() if k in CONTENT_LAYERS}
    style_targets = {
        k: gram_matrix(v) for k, v in extractor(style_img).items() if k in STYLE_LAYERS
    }

# %%
# 최적화 대상은 모델이 아니라 이미지다. 콘텐츠 이미지에서 출발한다
input_img = content_img.clone().requires_grad_(True)
optimizer = torch.optim.LBFGS([input_img])

step = 0
history = []


def closure():
    """L-BFGS는 한 번의 step 안에서 손실을 여러 번 다시 계산하므로 클로저로 넘긴다."""
    global step
    with torch.no_grad():
        input_img.clamp_(0, 1)  # 픽셀 값을 유효 범위로 유지

    optimizer.zero_grad()
    features = extractor(input_img)
    content_loss = sum(F.mse_loss(features[k], content_targets[k]) for k in CONTENT_LAYERS)
    style_loss = sum(F.mse_loss(gram_matrix(features[k]), style_targets[k]) for k in STYLE_LAYERS)
    loss = STYLE_WEIGHT * style_loss + CONTENT_WEIGHT * content_loss
    loss.backward()

    step += 1
    history.append((style_loss.item(), content_loss.item()))
    if step == 1 or step % 50 == 0 or (QUICK and step % 10 == 0):
        print(f"[{step:3d}] 스타일 손실 {style_loss.item():.6f} | ", end="")
        print(f"콘텐츠 손실 {content_loss.item():.4f}")
    return loss


while step < NUM_STEPS:
    optimizer.step(closure)

with torch.no_grad():
    output = input_img.clamp(0, 1)

# %%
# 결과 저장
result_path = output_dir("ch08") / "07_style_transfer_output.png"
to_pil_image(output[0].cpu()).save(result_path)
print(f"그림 저장: outputs/ch08/{result_path.name}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
for ax, (title, img) in zip(
    axes, [("content", content_img), ("style", style_img), ("output", output)]
):
    ax.imshow(img[0].permute(1, 2, 0).cpu().numpy())
    ax.set_title(title)
    ax.axis("off")
save_fig("ch08", "07_style_transfer")

plt.figure(figsize=(8, 4))
plt.plot([STYLE_WEIGHT * s for s, _ in history], label="style loss x weight")
plt.plot([CONTENT_WEIGHT * c for _, c in history], label="content loss x weight")
plt.yscale("log")
plt.xlabel("closure calls")
plt.legend()
save_fig("ch08", "07_style_transfer_loss")

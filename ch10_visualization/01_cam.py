"""10.1 설명 가능한 인공지능 - CAM(Class Activation Map)

모델이 이미지의 "어디를 보고" 그 클래스로 판단했는지를 히트맵으로 그린다.
CAM은 [마지막 합성곱 특징 맵] → [전역 평균 풀링(GAP)] → [FC 한 층] 구조에서만 쓸 수 있고,
클래스 c의 CAM은 "마지막 특징 맵의 각 채널 × FC 층에서 클래스 c로 가는 가중치"의 합이다.
ImageNet으로 사전 학습된 ResNet18을 그대로 써서 학습 없이 바로 확인한다.

실행: uv run python ch10_visualization/01_cam.py
"""

# %%
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from ptintro import DATA_DIR, get_device, save_fig

CHAPTER = "ch10"
IMG_SIZE = 224
device = get_device()
print(f"사용 장치: {device}")

# %%
# 사전 학습 모델 준비 (처음 실행할 때 가중치 약 45MB를 내려받는다)
# ResNet18의 끝부분은 layer4 → avgpool(GAP) → fc(512 → 1000) 이므로 CAM 조건에 딱 맞는다.
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to(device).eval()
categories = weights.meta["categories"]  # ImageNet 1000개 클래스 이름
print(f"fc 가중치 크기: {tuple(model.fc.weight.shape)}  (클래스 수, 마지막 특징 맵 채널 수)")

# %%
# 마지막 합성곱 특징 맵을 꺼내기 위한 forward hook
# layer4의 출력이 곧 GAP에 들어가는 특징 맵이다.
activation = {}


def save_activation(module, inputs, output):
    activation["final"] = output.detach()


hook = model.layer4.register_forward_hook(save_activation)

# %%
# 전처리: 이미지 전체를 보기 위해 가운데를 잘라내지 않고 224x224로 줄인다.
# 정규화 값은 사전 학습 때 쓴 ImageNet 평균/표준편차를 그대로 써야 한다.
preprocess = v2.Compose(
    [
        v2.ToImage(),
        v2.Resize((IMG_SIZE, IMG_SIZE)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# %%
@torch.no_grad()
def compute_cam(image: Image.Image, topk: int = 3):
    """상위 topk개 예측 클래스에 대한 CAM을 구한다."""
    x = preprocess(image).unsqueeze(0).to(device)
    logits = model(x)[0]  # (1000,)
    probs = logits.softmax(dim=0)
    top_probs, top_classes = probs.topk(topk)

    # 모델 추론만 GPU에서 하고, CAM 계산은 아주 가벼우므로 결과를 CPU로 가져와서 한다.
    logits = logits.cpu()
    feature_map = activation["final"][0].cpu()  # (512, 7, 7): 채널 k의 특징 맵 A_k
    fc_weight = model.fc.weight.cpu()  # (1000, 512): 클래스 c와 채널 k를 잇는 가중치 w_ck
    fc_bias = model.fc.bias.cpu()

    results = []
    for prob, cls in zip(top_probs.tolist(), top_classes.tolist()):
        # CAM의 핵심: CAM_c(i, j) = Σ_k w_ck · A_k(i, j)
        cam = torch.einsum("k,khw->hw", fc_weight[cls], feature_map)  # (7, 7)

        # 검증: GAP와 FC가 모두 선형이라 CAM의 평균 + 편향 = 그 클래스의 로짓이 된다.
        # 즉 CAM은 로짓을 위치별 기여도로 풀어 쓴 것이다.
        logit_from_cam = cam.mean() + fc_bias[cls]
        assert torch.allclose(logit_from_cam, logits[cls], atol=1e-3)

        # 7x7 → 원본 해상도로 키우고 0~1로 맞춘다 (교재의 cv2.resize 대신 F.interpolate).
        cam = F.interpolate(cam[None, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear")[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min())
        results.append((categories[cls], prob, logits[cls].item(), cam.numpy()))
    return results


# %%
# 이미지별로 원본과 상위 3개 클래스의 CAM을 겹쳐 그린다.
# 같은 이미지라도 클래스에 따라 모델이 주목하는 위치가 달라지는 것을 볼 수 있다.
image_names = ["imgB.jpg", "imgA.jpg"]
TOPK = 3

fig, axes = plt.subplots(len(image_names), TOPK + 1, figsize=(4 * (TOPK + 1), 4 * len(image_names)))
for row, name in enumerate(image_names):
    image = Image.open(DATA_DIR / name).convert("RGB")
    shown = image.resize((IMG_SIZE, IMG_SIZE))
    results = compute_cam(image, TOPK)

    axes[row, 0].imshow(shown)
    axes[row, 0].set_title(name)
    print(f"\n[{name}]")
    for col, (label, prob, logit, cam) in enumerate(results, start=1):
        print(f"  {col}위: {label:<20} 확률 {prob:6.2%}  로짓 {logit:6.2f} (= CAM 평균 + 편향)")
        axes[row, col].imshow(shown)
        axes[row, col].imshow(cam, cmap="jet", alpha=0.45)  # 히트맵을 반투명하게 겹친다
        axes[row, col].set_title(f"{label} ({prob:.1%})")
    for ax in axes[row]:
        ax.axis("off")
plt.tight_layout()
save_fig(CHAPTER, "cam")

hook.remove()  # 다 쓴 hook은 떼어 낸다

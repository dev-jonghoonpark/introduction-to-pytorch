import deep_kmeans
import torch
from deep_kmeans import (
    LATENT_SIZE,
    NUM_CLUSTERS,
    Decoder,
    Encoder,
    KMeans,
    load_checkpoint,
    load_data,
    predict,
    save_checkpoint,
)

from ptintro import MODEL_DIR

# 예제 스크립트가 저장해 둔 가중치(models/deep_kmeans.pth)를 덮어쓰지 않도록 demo에서는 다른 파일에 저장한다
deep_kmeans.CKPT_PATH = MODEL_DIR / "deep_kmeans_walkthrough.pth"

torch.manual_seed(0)
device = torch.device("cpu")
_, test_x, _ = load_data(device)
test_x = test_x[:500]


def make_models():
    return Encoder(LATENT_SIZE), Decoder(LATENT_SIZE), KMeans(NUM_CLUSTERS, LATENT_SIZE)


print("1) 세 모듈의 state_dict 를 딕셔너리 하나에 담아 파일 하나로 저장한다")
encoder, decoder, kmeans = make_models()
save_checkpoint(encoder, decoder, kmeans)
path = deep_kmeans.CKPT_PATH
print(f"   저장: models/{path.name}  ({path.stat().st_size / 1024:.0f} KB)")
state = torch.load(path, weights_only=True)
for key, sd in state.items():
    print(
        f"   {key:<8}: 텐서 {len(sd)}개, 숫자 {sum(v.numel() for v in sd.values()):>6,}개  {list(sd)[:2]}{' ...' if len(sd) > 2 else ''}"
    )
print("   → 군집 중심도 nn.Parameter 라서 kmeans.state_dict() 에 'centroids' 로 들어 있다")
print()

print("2) 새로 만든 모델은 저장한 모델과 다르다. 불러오면 같아진다")
latents, y_pred = predict(encoder, kmeans, test_x)
encoder2, decoder2, kmeans2 = make_models()
latents2, y_pred2 = predict(encoder2, kmeans2, test_x)
print(
    f"   불러오기 전: 잠재 변수 최대 차이 {abs(latents - latents2).max():.4f},  군집 번호 일치 {(y_pred == y_pred2).mean():.3f}"
)
load_checkpoint(encoder2, decoder2, kmeans2, device)
latents2, y_pred2 = predict(encoder2, kmeans2, test_x)
print(
    f"   불러오기 후: 잠재 변수 최대 차이 {abs(latents - latents2).max():.4f},  군집 번호 일치 {(y_pred == y_pred2).mean():.3f}"
)
print(f"   중심이 같은가: {torch.equal(kmeans.centroids, kmeans2.centroids)}")
with torch.no_grad():
    same = torch.equal(decoder(encoder(test_x)), decoder2(encoder2(test_x)))
print(f"   복원 이미지가 같은가: {same}")
print()

print("3) 중심을 빼고 저장했다면")
kmeans3 = KMeans(NUM_CLUSTERS, LATENT_SIZE)
_, y_pred3 = predict(encoder2, kmeans3, test_x)
print(
    f"   인코더만 불러오고 중심은 새로 만든 경우: 군집 번호 일치 {(y_pred == y_pred3).mean():.3f}"
)
print("   → 인코더가 같아도 중심이 다르면 군집 번호가 달라진다. 셋을 함께 저장하는 이유다")

path.unlink()  # demo가 만든 파일은 지운다

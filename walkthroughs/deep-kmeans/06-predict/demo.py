import numpy as np
import torch
from deep_kmeans import LATENT_SIZE, NUM_CLUSTERS, Encoder, KMeans, cluster_acc, load_data, predict
from sklearn.cluster import KMeans as SklearnKMeans

torch.set_num_threads(1)
torch.manual_seed(42)
device = torch.device("cpu")
_, test_x, test_y = load_data(device)
N_TEST = 2000  # demo에서는 테스트 10,000장 가운데 2,000장만 쓴다
test_x, test_y = test_x[:N_TEST], test_y[:N_TEST]

encoder = Encoder(LATENT_SIZE)
kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)

print("1) predict: 이미지 묶음 → (잠재 변수, 군집 번호)")
latents, y_pred = predict(encoder, kmeans, test_x)
print(f"   test_x  : {tuple(test_x.shape)}  torch.Tensor")
print(f"   latents : {latents.shape}  {type(latents).__name__} {latents.dtype}")
print(
    f"   y_pred  : {y_pred.shape}  {type(y_pred).__name__} {y_pred.dtype}  앞 10개 {y_pred[:10].tolist()}"
)
print("   → 넘파이로 돌려주므로 cluster_acc, scikit-learn, matplotlib 에 바로 넘길 수 있다")
print()

print("2) 아직 아무것도 학습하지 않은 상태에서 군집은 어떻게 나뉘나")
print(f"   군집별 이미지 수: {np.bincount(y_pred, minlength=NUM_CLUSTERS).tolist()}")
print(f"   군집 정확도: {cluster_acc(test_y, y_pred):.3f}")
most = np.bincount(test_y).argmax()
print(
    f"   가장 많은 숫자 {most} 의 비율: {(test_y == most).mean():.3f}  ← 전부 한 군집이면 정확도는 이 값이 된다"
)
print()

print("3) 왜 한 군집으로 몰리나: 잠재 변수와 중심이 있는 곳이 다르다")
print(
    f"   {latents.min():.3f} ~ {latents.max():.3f}  ← 잠재 변수 값의 범위 (원점 바로 옆에 뭉쳐 있다)"
)
centroids = kmeans.centroids.detach()
print(
    f"   {centroids.min().item():.3f} ~ {centroids.max().item():.3f}  ← 중심 값의 범위 (torch.rand 로 0~1 에 흩어 놓았다)"
)
dist = torch.cdist(torch.from_numpy(latents).mean(dim=0, keepdim=True), centroids)[0]
print("   잠재 변수 평균에서 각 중심까지의 거리:")
print("   " + "  ".join(f"{k}:{d:.2f}" for k, d in enumerate(dist.tolist())))
print(
    f"   잠재 변수 평균에서 가장 먼 잠재 변수까지의 거리: {np.linalg.norm(latents - latents.mean(axis=0), axis=1).max():.2f}"
)
print(
    f"   → 점들이 퍼진 폭보다 중심까지의 거리가 훨씬 커서, 모든 점에게 가장 가까운 중심이 {dist.argmin().item()}번 하나다"
)
print()

print(
    "4) 중심을 점들이 있는 곳에 놓아 주면: 같은 잠재 변수에 scikit-learn K-평균을 돌려 그 중심을 넣는다"
)
sk = SklearnKMeans(n_clusters=NUM_CLUSTERS, n_init=3, random_state=0).fit(latents)
with torch.no_grad():
    kmeans.centroids.copy_(torch.from_numpy(sk.cluster_centers_))
_, y_pred = predict(encoder, kmeans, test_x)
print(f"   군집별 이미지 수: {np.bincount(y_pred, minlength=NUM_CLUSTERS).tolist()}")
print(f"   scikit-learn 이 매긴 군집 번호와 일치하는 비율: {(y_pred == sk.labels_).mean():.3f}")
print(f"   군집 정확도: {cluster_acc(test_y, y_pred):.3f}  (인코더는 여전히 학습 전)")
print(
    "   → KMeans 모듈의 forward 는 K-평균의 '배정' 단계 그대로다. 결과를 가르는 것은 중심이 어디에 있느냐다"
)

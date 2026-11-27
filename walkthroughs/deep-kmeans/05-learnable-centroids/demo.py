import torch
from deep_kmeans import LATENT_SIZE, NUM_CLUSTERS, KMeans
from torch import nn

torch.manual_seed(0)


def fmt(rows: torch.Tensor) -> str:
    return "  ".join("(" + ", ".join(f"{v:5.2f}" for v in row) + ")" for row in rows.tolist())


print("1) 군집 중심은 모델의 파라미터다")
kmeans = KMeans(NUM_CLUSTERS, LATENT_SIZE)
for name, p in kmeans.named_parameters():
    print(
        f"   {name}: {tuple(p.shape)}  requires_grad={p.requires_grad}  값 {p.min().item():.2f}~{p.max().item():.2f}"
    )
print(
    f"   → 중심 {NUM_CLUSTERS}개 × 잠재 변수 {LATENT_SIZE}차원 = 숫자 {kmeans.centroids.numel()}개. Linear 층의 weight 와 똑같이 옵티마이저에 넘길 수 있다"
)
print()

print("2) forward: 점마다 가장 가까운 중심을 고른다")
z = torch.rand(6, LATENT_SIZE, requires_grad=True)  # 인코더 출력 역할을 하는 점 6개
assign, centers = kmeans(z)
print(f"   z       : {tuple(z.shape)}")
print(
    f"   cdist   : {tuple(torch.cdist(z, kmeans.centroids).shape)}  ← cdist(z, centroids). 점 6개 × 중심 10개의 거리 표"
)
print(f"   assign  : {assign.tolist()}  requires_grad={assign.requires_grad}  ← 군집 번호")
print(
    f"   centers : {tuple(centers.shape)}  grad_fn={type(centers.grad_fn).__name__}  ← 그 군집의 중심"
)
print(
    f"   centers 가 centroids[assign] 과 같은가: {torch.equal(centers, kmeans.centroids[assign])}"
)
print()

print("3) 군집 손실 = 점과 자기 중심 사이의 거리(MSE). 기울기는 어디로 가나")
loss = nn.functional.mse_loss(z, centers)
loss.backward()
print(f"   손실 {loss.item():.4f}")
grad_norm = kmeans.centroids.grad.norm(dim=1)
for k in range(NUM_CLUSTERS):
    n = (assign == k).sum().item()
    tail = "  ← 배정된 점이 없어 기울기 0" if n == 0 else ""
    print(f"   중심 {k}: 배정된 점 {n}개, 기울기 크기 {grad_norm[k].item():.4f}{tail}")
print(f"   z 의 기울기 크기 {z.grad.norm().item():.4f}  ← 점(인코더) 쪽으로도 기울기가 흐른다")
print("   → 중심은 자기 점들 쪽으로, 점은 자기 중심 쪽으로 서로 끌려간다")
print()

print("4) 2차원 장난감 데이터: 덩어리 3개(각 100개 점)를 경사하강법으로 찾아가나")
blob_means = torch.tensor([[0.2, 0.2], [0.8, 0.3], [0.5, 0.9]])
points = torch.cat([m + 0.05 * torch.randn(100, 2) for m in blob_means])
toy = KMeans(3, 2)
optimizer = torch.optim.SGD(toy.parameters(), lr=0.5)
for step in range(31):
    assign, centers = toy(points)
    loss = nn.functional.mse_loss(points, centers)
    if step in (0, 1, 5, 10, 30):
        print(f"   스텝 {step:2d} 중심 : {fmt(toy.centroids.detach())}   손실 {loss.item():.4f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
sizes = torch.bincount(assign, minlength=3).tolist()
print(f"   실제 평균    : {fmt(blob_means)}  ← 덩어리를 만들 때 쓴 평균")
print(f"   군집별 점 개수 {sizes}")
print(
    "   → 보통의 K-평균은 중심을 '배정된 점들의 평균'으로 한 번에 옮긴다. 여기서는 손실의 기울기를 따라 조금씩 간다. 도착점은 같다"
)
print()

print("5) 같은 점들을 멀리(+5) 옮겨 놓으면: 0~1 사이에서 출발한 중심에서 보면 전부 '저 멀리'")
far_points = points + 5
toy = KMeans(3, 2)
start = toy.centroids.detach().clone()
optimizer = torch.optim.SGD(toy.parameters(), lr=0.5)
for step in range(31):
    assign, centers = toy(far_points)
    loss = nn.functional.mse_loss(far_points, centers)
    if step == 0:
        print(f"   스텝  0 군집별 점 개수 {torch.bincount(assign, minlength=3).tolist()}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(f"   스텝 30 군집별 점 개수 {torch.bincount(assign, minlength=3).tolist()}")
print(f"   스텝  0 중심 : {fmt(start)}")
print(f"   스텝 30 중심 : {fmt(toy.centroids.detach())}")
print(f"   점들 평균    : {fmt(far_points.mean(dim=0, keepdim=True))}")
print(
    "   → 점을 독차지한 중심 하나만 전체 평균으로 가고, 나머지는 제자리다. 점을 배정받지 못한 중심은 움직일 이유(기울기)가 없다"
)

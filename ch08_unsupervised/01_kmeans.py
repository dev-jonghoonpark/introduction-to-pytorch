"""8.2 K-평균 알고리즘

라벨 없이 데이터를 K개의 군집으로 나누는 K-평균 알고리즘을 파이토치 텐서 연산만으로 구현한다.
"가장 가까운 중심에 할당 → 군집 평균으로 중심 갱신"을 반복하고, K를 바꿔 가며 결과를 그린다.
동심원 데이터는 K-평균이 잘 풀지 못하는 대표적인 예라는 점도 함께 확인할 수 있다.

실행: uv run python ch08_unsupervised/01_kmeans.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import make_circles

from ptintro import save_fig, set_seed

set_seed(42)

# %%
# 데이터: 안쪽 원과 바깥쪽 원으로 이루어진 2차원 점 500개
x_np, y_np = make_circles(n_samples=500, noise=0.1, random_state=42)
x = torch.tensor(x_np, dtype=torch.float32)
print("데이터 크기:", tuple(x.shape))

plt.figure(figsize=(6, 5))
plt.scatter(x_np[:, 0], x_np[:, 1], c=y_np, s=15)
plt.title("make_circles (true labels)")
save_fig("ch08", "01_kmeans_data")


# %%
def kmeans(x: torch.Tensor, num_clusters: int, max_iter: int = 30):
    """K-평균 알고리즘. (각 점의 군집 번호, 중심, 반복 횟수)를 돌려준다."""
    n = x.size(0)
    # 초기 중심: 데이터에서 무작위로 K개를 뽑는다
    centroids = x[torch.randperm(n)[:num_clusters]].clone()

    for step in range(1, max_iter + 1):
        # 1) 할당: 모든 점과 모든 중심 사이의 거리 (N, K)를 한 번에 구해 가장 가까운 중심을 고른다
        assign = torch.cdist(x, centroids).argmin(dim=1)

        # 2) 갱신: 각 군집에 속한 점들의 평균을 새 중심으로 삼는다
        new_centroids = centroids.clone()
        for k in range(num_clusters):
            members = x[assign == k]
            if len(members) == 0:
                # 빈 군집은 임의의 점으로 다시 초기화한다
                new_centroids[k] = x[torch.randint(n, (1,)).item()]
            else:
                new_centroids[k] = members.mean(dim=0)

        # 중심이 더 움직이지 않으면 수렴한 것이므로 멈춘다
        if torch.allclose(new_centroids, centroids, atol=1e-6):
            break
        centroids = new_centroids

    assign = torch.cdist(x, centroids).argmin(dim=1)
    return assign, centroids, step


# %%
# K를 바꿔 가며 군집 결과를 비교한다
ks = [2, 3, 5, 10]
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, k in zip(axes.flat, ks):
    assign, centroids, steps = kmeans(x, k)
    # 군집 내 제곱 거리 합(inertia): 작을수록 점들이 중심에 모여 있다
    inertia = ((x - centroids[assign]) ** 2).sum().item()
    print(f"K={k:2d} | 반복 {steps:2d}회 | 군집 내 제곱 거리 합 {inertia:7.2f}")

    # matplotlib에는 넘파이 배열로 바꿔서 넘긴다
    centers = centroids.numpy()
    ax.scatter(x_np[:, 0], x_np[:, 1], c=assign.numpy(), s=15, cmap="tab10")
    ax.plot(centers[:, 0], centers[:, 1], "*", color="black", markersize=18)
    ax.set_title(f"K = {k}")
save_fig("ch08", "01_kmeans_result")

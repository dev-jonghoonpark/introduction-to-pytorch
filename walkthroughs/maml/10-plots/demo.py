import os
from pathlib import Path

import maml
import matplotlib.pyplot as plt
import torch
from maml import META_ITERS, Regressor, meta_train, plot_adaptation, plot_loss, plot_tasks

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

N_ITERS = 1500
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter, name):
    """ptintro.save_fig 대신 쓴다. outputs/<장>/ 이 아니라 이 페이지의 그림 폴더에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


maml.save_fig = save_fig_here  # 저장 위치만 바꿔 끼운다. 그림을 그리는 코드는 그대로다

print(
    f"※ 완성본은 메타 학습을 {META_ITERS:,}번 한다. 이 demo는 1분 안에 끝나도록 {N_ITERS:,}번으로 줄였다"
)
print(
    "   그림은 save_fig 가 outputs/ch11/ 에 저장한다. 여기서는 이 페이지에 보이도록 저장 위치만 바꿨다"
)
print()

print("1) plot_tasks(): 과제 5개")
torch.manual_seed(0)
plot_tasks()
print("   → 진폭과 위상이 제각각인 사인 곡선이다. 1단계 demo의 그림에서 점을 뺀 것과 같다")
print()

print(f"2) plot_loss(loss_history): 메타 학습 {N_ITERS:,}번의 손실")
torch.manual_seed(0)
model = Regressor()
history = meta_train(model, n_iters=N_ITERS)
plot_loss(history)
print("   → 옅은 선이 외부 루프 한 번 한 번의 값, 진한 선이 50회 이동 평균이다")
print()

print("3) plot_adaptation(models, a, b): 과제 하나(a = 3, b = π/2)에서 적응 전후의 곡선")
torch.manual_seed(1)
random_model = Regressor()
torch.manual_seed(3)
a, b = torch.tensor([3.0]), torch.tensor([torch.pi / 2])
plot_adaptation({"MAML init": model, "Random init": random_model}, a, b)
print(
    "   → 왼쪽(MAML): 0걸음(점선)부터 봉우리와 골이 정답과 같은 자리에 있다. 걸음을 더할수록 높이가 정답에 가까워진다"
)
print("   → 오른쪽(무작위 초깃값): 10걸음을 가도 0 근처의 거의 곧은 선이다")

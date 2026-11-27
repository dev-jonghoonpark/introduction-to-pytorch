import os
from pathlib import Path

# main() 은 인자를 받지 않는다. 데이터 크기와 에폭 수는 환경 변수 QUICK 으로만 줄일 수 있다.
# ptintro 가 import 될 때 이 값을 읽으므로 import 보다 먼저 켠다.
os.environ["QUICK"] = "1"

import deep_kmeans
import matplotlib.pyplot as plt
import torch

from ptintro import MODEL_DIR

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)


def save_fig_here(chapter: str, name: str) -> None:
    """ptintro.save_fig 대신 쓴다. 이 페이지에 보이도록 단계 폴더의 images/ 에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=80, bbox_inches="tight")
    plt.close()
    print(f"[[image:{name}]]")


# 전체 실행으로 만들어 둔 그림(outputs/ch08/)과 가중치(models/deep_kmeans.pth)를 덮어쓰지 않도록
# demo에서는 저장 위치만 바꿔 끼운다. 그 밖에는 main() 을 그대로 부른다.
deep_kmeans.save_fig = save_fig_here
deep_kmeans.CKPT_PATH = MODEL_DIR / "deep_kmeans_walkthrough.pth"
torch.set_num_threads(1)

print(
    "QUICK=1 로 main() 을 부른다: 학습 2,000장, 테스트 1,000장, 3 에폭 (전체 실행은 60,000장, 30 에폭)"
)
print("-" * 70)
deep_kmeans.main()
print("-" * 70)
steps = 3 * len(torch.arange(2000).split(deep_kmeans.BATCH_SIZE))
print(f"이 실행에서 옵티마이저가 움직인 횟수: 3 에폭 × 16 스텝 = {steps} 스텝")
_, _, test_y = deep_kmeans.load_data(torch.device("cpu"))
share = (test_y == torch.tensor(test_y).mode().values.item()).mean()
print(f"테스트 {len(test_y):,}장에서 가장 많은 숫자의 비율: {share:.3f}")
print("→ 군집 정확도가 처음부터 끝까지 이 값 그대로다. 모든 테스트 이미지가 한 군집에 들어가 있다")
print("  (위 t-SNE 그림의 오른쪽이 한 색이다)")
print(
    "→ 코드가 끝까지 도는지 확인하는 실행이다. 군집이 나뉘는 것을 보려면 QUICK 없이 전체를 돌려야 한다"
)

deep_kmeans.CKPT_PATH.unlink()  # demo가 만든 파일은 지운다

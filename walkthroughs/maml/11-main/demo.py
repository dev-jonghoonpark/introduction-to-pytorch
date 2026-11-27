import os
from pathlib import Path

os.environ["QUICK"] = "1"  # ptintro가 처음 import될 때 읽으므로 maml보다 먼저 켠다

import maml
import matplotlib.pyplot as plt
import torch

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
saved = []


def save_fig_here(chapter, name):
    """ptintro.save_fig 대신 쓴다. outputs/<장>/ 이 아니라 이 페이지의 그림 폴더에 저장한다."""
    plt.savefig(image_dir / f"{name}.png", dpi=100, bbox_inches="tight")
    plt.close()
    saved.append(name)
    print(f"그림 저장: {name}.png")


maml.save_fig = save_fig_here  # 저장 위치만 바꿔 끼운다

print("※ 완성본을 그대로 돌리면 메타 학습 5,000번이라 CPU에서 2분쯤 걸린다")
print("   그래서 환경 변수 QUICK=1 을 켜고 main()을 부른다. 코드는 한 줄도 바꾸지 않는다")
print(f"   META_ITERS = {maml.META_ITERS} (평소 5,000),  TEST_TASKS = {maml.TEST_TASKS} (평소 200)")
print()

print("1) maml.main() 실행 (두 점선 사이가 main()이 찍은 것)")
print("-" * 60)
maml.main()
print("-" * 60)
print()

print("2) main()이 남긴 그림 세 장:", ", ".join(saved))
print("   마지막 그림(적응 전후의 곡선)")
print("[[image:maml_regression_adaptation]]")
print(
    "   → 100번으로는 초깃값이 아직 덜 학습됐다. 처음부터 끝까지 오류 없이 이어진다는 것만 확인했다"
)
print("   → 5,000번을 다 돌린 결과는 설명의 '전체 실행 기록'에 있다")

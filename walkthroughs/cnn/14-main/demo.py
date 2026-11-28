import os
import re
import shutil
from pathlib import Path

os.environ["QUICK"] = "1"  # ptintro가 처음 import될 때 읽으므로 resnet보다 먼저 켠다

import resnet
import torch

from ptintro import OUTPUT_DIR, ROOT, epochs

torch.set_num_threads(4)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

print("※ 완성본을 그대로 돌리면 50,000장으로 10에폭(3,910번 갱신)이라 CPU에서 1시간이 넘게 걸린다.")
print("   그래서 환경 변수 QUICK=1 을 켜고 main()을 부른다. 코드는 한 줄도 바꾸지 않는다")
trainloader, testloader = resnet.make_loaders()
n_epochs = epochs(10, quick=1)
print(
    f"   subset(trainset, 1000) → 학습 {len(trainloader.dataset):,}장 (배치 {len(trainloader)}개)"
)
print(f"   subset(testset, 500)   → 평가 {len(testloader.dataset):,}장")
print(f"   epochs(10, quick=1)    → {n_epochs}에폭  ⇒ 모두 {len(trainloader) * n_epochs}번 갱신")
print()

print("1) resnet.main() 실행 (두 점선 사이가 main()이 찍은 것)")
print("-" * 60)
resnet.main()
print("-" * 60)
print(
    f"   → {len(trainloader) * n_epochs}번 갱신으로는 찍는 수준을 못 벗어난다. 처음부터 끝까지 오류 없이 이어진다는 것만 확인했다"
)
print()

print("2) main()이 남긴 파일")
files = [
    resnet.MODEL_PATH,
    OUTPUT_DIR / "ch06" / "resnet_history.png",
    OUTPUT_DIR / "ch06" / "resnet_predictions.png",
]
for path in files:
    print(f"   {path.relative_to(ROOT)!s:<38} {path.stat().st_size / 1024:9.1f} KB")
print()

full_run = Path(__file__).resolve().parent.parent / "full_run"
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
log = (full_run / "log.txt").read_text().rstrip()
print(
    "3) QUICK 없이 완성본을 그대로 돌린 결과 (50,000장 × 10에폭 = 3,910번 갱신, 미리 돌려 저장해 둔 것)"
)
print("   왼쪽 숫자는 시작부터 흐른 시간(초)이다. CPU 스레드 5개로 돌렸다")
print("-" * 60)
print(log)
print("-" * 60)
epochs_log = [
    (int(m[1]), float(m[2]), float(m[3]))
    for m in re.finditer(
        r"^\s*(\d+)s \| \[\s*\d+/10\] 학습 손실 ([\d.]+) \| 평가 정확도\s+([\d.]+)%",
        log,
        re.MULTILINE,
    )
]
seconds = int(re.findall(r"^\s*(\d+)s", log, re.MULTILINE)[-1])
final = float(re.search(r"평가 정확도: ([\d.]+)%", log)[1])
per_class = {m[1]: float(m[2]) for m in re.finditer(r"\|\s+(\w+)\s+([\d.]+)%$", log, re.MULTILINE)}
best_epoch = max(range(10), key=lambda i: epochs_log[i][2])
print(
    f"   → 평가용 10,000장의 정확도 {final:.2f}%. 찍으면 10%다. 처음부터 끝까지 {seconds:,}초({seconds / 60:.0f}분) 걸렸다"
)
print(
    f"   → 1에폭 {epochs_log[0][2]:.2f}%, 2에폭 {epochs_log[1][2]:.2f}%로 초반에 크게 오르고, {best_epoch + 1}에폭의 {epochs_log[best_epoch][2]:.2f}%가 가장 높다"
)
print(
    f"   → 그 뒤로 학습 손실은 {epochs_log[best_epoch][1]:.3f}에서 {epochs_log[-1][1]:.3f}까지 계속 내려가는데 평가 정확도는 81%대에 머문다. "
    "학습용 사진을 외우기 시작한 것이다(과적합)"
)
ranked = sorted(per_class, key=per_class.get)
print(
    f"   → 클래스별로 가장 높은 것은 {ranked[-1]}({per_class[ranked[-1]]:.1f}%)와 {ranked[-2]}({per_class[ranked[-2]]:.1f}%), "
    f"가장 낮은 것은 {ranked[0]}({per_class[ranked[0]]:.1f}%)와 {ranked[1]}({per_class[ranked[1]]:.1f}%)다"
)
print()

print("4) 에폭별 학습 손실과 평가 정확도 (resnet_history.png)")
shutil.copy(full_run / "history.png", image_dir / "full-history.png")
print("[[image:full-history]]")
print(
    "   → 왼쪽 손실 곡선은 끝까지 내려가고, 오른쪽 정확도 곡선은 6에폭부터 평평하다. 두 곡선이 갈라지는 곳이 과적합의 시작이다"
)
print()

print("5) 평가용 앞의 24장에 대한 예측 (resnet_predictions.png)")
shutil.copy(full_run / "predictions.png", image_dir / "full-predictions.png")
print("[[image:full-predictions]]")
print("   → 24장을 모두 맞혔다(전부 초록). 13단계의 작은 모델은 같은 24장 가운데 9장을 맞혔다")
print("   → 전체 정확도가 81%이니 다른 24장을 고르면 네댓 장은 틀린다. 이 24장이 쉬운 편이었다")

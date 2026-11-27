import os
import shutil
from pathlib import Path

os.environ["QUICK"] = "1"  # ptintro가 처음 import될 때 읽으므로 gan보다 먼저 켠다

import gan
import torch

from ptintro import OUTPUT_DIR, ROOT, epochs

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

print(
    "※ 완성본을 그대로 돌리면 60,000장으로 30에폭(18,000번 갱신)이라 CPU에서 1분 안에 끝나지 않는다."
)
print("   그래서 환경 변수 QUICK=1 을 켜고 main()을 부른다. 코드는 한 줄도 바꾸지 않는다")
loader = gan.make_loader()
print(f"   subset(trainset, 2000) → 그림 {len(loader.dataset):,}장 (배치 {len(loader)}개)")
print(
    f"   epochs(30, quick=2)    → {epochs(30, quick=2)}에폭  ⇒ 모두 {len(loader) * epochs(30, quick=2)}번 갱신"
)
print()

print("1) gan.main() 실행 (두 점선 사이가 main()이 찍은 것)")
print("-" * 60)
gan.main()
print("-" * 60)
print()

print("2) main()이 남긴 파일")
files = [
    gan.GENERATOR_PATH,
    gan.DISCRIMINATOR_PATH,
    OUTPUT_DIR / "ch08" / "05_gan_progress.gif",
    OUTPUT_DIR / "ch08" / "05_gan_last_epoch.png",
    OUTPUT_DIR / "ch08" / "05_gan_loss.png",
    OUTPUT_DIR / "ch08" / "05_gan_samples.png",
]
for path in files:
    print(f"   {path.relative_to(ROOT)!s:<42} {path.stat().st_size / 1024:8.1f} KB")
print()

print("3) 마지막 그림 05_gan_samples.png: 저장한 생성자를 불러와 새 잡음 64개로 만든 것")
image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(OUTPUT_DIR / "ch08" / "05_gan_samples.png", image_dir / "samples.png")
print("[[image:samples]]")
print(
    f"   → {len(loader) * epochs(30, quick=2)}번 갱신으로는 아직 잡음이다. 처음부터 끝까지 오류 없이 이어진다는 것만 확인했다"
)
print("   → 옷 모양이 나오는 과정은 8단계(960번 갱신)의 그림을 보면 된다")

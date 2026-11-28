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
print()

print(
    "4) QUICK 없이 완성본을 그대로 돌린 결과 (60,000장 × 30에폭 = 18,000번 갱신, 미리 돌려 저장해 둔 것)"
)
full_run = Path(__file__).resolve().parent.parent / "full_run"
print("-" * 60)
print((full_run / "log.txt").read_text().rstrip())
print("-" * 60)
print("   같은 잡음 64개로 에폭마다 만든 그림 (GIF에서 여섯 장을 뽑았다)")
shutil.copy(full_run / "frames.png", image_dir / "full-frames.png")
print("[[image:full-frames]]")
print(
    "   → 1에폭은 잡음, 2~5에폭은 윗옷 한 종류뿐이다. 10에폭부터 바지와 신발이 섞이고 30에폭에는 종류가 고르게 나온다"
)
print("   학습에 쓰지 않은 새 잡음 64개로 만든 그림 (05_gan_samples.png)")
shutil.copy(full_run / "samples.png", image_dir / "full-samples.png")
print("[[image:full-samples]]")
print(
    "   → 티셔츠, 긴소매, 바지, 원피스, 신발을 알아볼 수 있다. 윤곽은 맞지만 점이 흩어져 있고 흐릿하다"
)
print("   두 손실의 변화 (05_gan_loss.png)")
shutil.copy(full_run / "loss.png", image_dir / "full-loss.png")
print("[[image:full-loss]]")
print(
    "   → 생성자 손실은 3.79에서 1.43으로 내려가고 판별자 손실은 0.70에서 0.93으로 올라간다. 판별자가 점점 덜 확신한다"
)
print()

print("5) 더 오래 돌리면, 그리고 합성곱으로 바꾸면 (모두 미리 돌려 저장해 둔 것)")
print("   교재와 같은 151에폭(90,600번 갱신, CPU 44분)의 기록. 10에폭마다 한 줄")
print("-" * 60)
print((full_run.parent / "full_run_151" / "log.txt").read_text().rstrip())
print("-" * 60)
shutil.copy(full_run.parent / "full_run_151" / "frames.png", image_dir / "long-frames.png")
print("[[image:long-frames]]")
print(
    "   → 30에폭 이후로는 부츠와 가방처럼 종류가 늘고 윤곽이 또렷해진다. 흩어진 점은 151에폭에도 남는다"
)
print()
print("   같은 데이터로 학습한 DCGAN(06_dcgan.py) 5에폭(3,000번 갱신, CPU 31분)의 기록")
print("-" * 60)
print((full_run.parent / "full_run_dcgan" / "log.txt").read_text().rstrip())
print("-" * 60)
print("   새 잡음 64개로 만든 그림 세 가지를 나란히 놓았다")
shutil.copy(full_run / "compare.png", image_dir / "compare.png")
print("[[image:compare]]")
print("   → Vanilla GAN은 5배 더 돌려도 점이 튄다. DCGAN은 갱신 횟수가 30분의 1인데 면이 매끈하다")
print("   → DCGAN도 완벽하지는 않다. 모양이 뭉개진 그림이 섞여 있다")

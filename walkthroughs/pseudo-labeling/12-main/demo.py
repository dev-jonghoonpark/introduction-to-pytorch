import os
from pathlib import Path

# 완성본에 원래 들어 있는 빠른 점검 모드(QUICK=1)를 켜고 main() 을 그대로 부른다.
# ptintro 가 import 될 때 이 값을 읽으므로 import 보다 먼저 정해야 한다.
os.environ["QUICK"] = "1"

import pseudo_labeling as pl

print("※ 이 demo는 QUICK=1 로 돌린다: 에폭 60 → 10, 라벨 없는 데이터 58,800 → 5,000장, 평가 10,000 → 2,000장.")
print(f"  (EPOCHS={pl.EPOCHS}, T1={pl.T1}, T2={pl.T2})  짧게 돌린 결과이니 방법의 우열을 여기서 판단하면 안 된다.")
print()
print("1) main() 의 출력 (QUICK=1)")
print("-" * 78)
pl.main()
print("-" * 78)
print()

print("2) 기록: 줄이지 않고 돌린 전체 실행 (60 에폭, CPU에서 약 3분)")
print("   이 demo가 지금 계산한 것이 아니다. `uv run python ch09_improvement/09_pseudo_labeling.py` 를")
print("   한 번 돌려 받은 출력을 full_run.txt 에 저장해 두고 그대로 보여 준다.")
print("-" * 78)
print(Path("full_run.txt").read_text().rstrip())
print("-" * 78)
print()

print("3) 기록: 대조 실험 (완성본에는 없다. 11단계 demo의 4)와 같은 실험을 60 에폭으로 한 번 돌린 결과)")
print("   방법 2는 기준 모델에서 이어서 60 에폭을 더 학습한다. 의사 라벨 없이 그만큼 더 학습하면 얼마인지 잰 것이다.")
print("-" * 78)
print(Path("control_run.txt").read_text().rstrip())
print("-" * 78)

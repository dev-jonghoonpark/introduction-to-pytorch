import pseudo_labeling as pl
import torch

from ptintro import MODEL_DIR, set_seed

# demo는 1분 안에 끝나야 해서 60 에폭 대신 30 에폭만 돈다. 스케줄 구간도 같은 비율로 다시 잡는다.
# (EPOCHS, T1, T2 는 모듈 상수라서 함수들이 부를 때마다 이 값을 읽는다)
pl.EPOCHS = 30
pl.T1, pl.T2 = int(pl.EPOCHS * 0.2), int(pl.EPOCHS * 0.7)

set_seed(0)
device = torch.device("cpu")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
data = pl.load_data()

print(f"※ 이 demo는 에폭을 60 → {pl.EPOCHS}으로 줄여서 돌린다 (T1={pl.T1}, T2={pl.T2}). 데이터는 줄이지 않았다.")
print("  아래 숫자는 '짧게 돌린 결과'다. 60 에폭 전체 실행 기록은 12단계에 있다.")
print()

print("1) 기준 모델: fit(model, data, path)  ← 라벨 없는 데이터 로더를 주지 않는다")
_, baseline_acc = pl.train_baseline(data, device)
print(f"   평가 정확도 {baseline_acc:.2f}%")
print()

print("2) 방법 1: fit(model, data, path, unlabeled_loader, online=True)")
online_acc = pl.train_online_pseudo(data, device)
print(f"   평가 정확도 {online_acc:.2f}%")
print()

print("3) 두 학습은 어디서부터 달라지나")
print("   둘 다 set_seed(0) 으로 시작하고 α=0 인 동안은 라벨 없는 데이터를 꺼내지 않는다.")
print(f"   그래서 에폭 0~{pl.T1}의 검증 정확도는 위 두 기록에서 똑같고, α가 0보다 커지는 에폭 {pl.T1 + 1}부터 갈린다.")
print()

print(f"4) 비교 ({pl.EPOCHS} 에폭, 시드 하나)")
print(f"   기준(라벨 데이터만)        {baseline_acc:.2f}%")
print(f"   방법 1(학습 중 의사 라벨)  {online_acc:.2f}%   (기준 대비 {online_acc - baseline_acc:+.2f}%p)")
n_test = len(data.x_test)
print(f"   차이 {abs(online_acc - baseline_acc):.2f}%p는 평가 {n_test:,}장 가운데 {round(abs(online_acc - baseline_acc) / 100 * n_test)}장이다")
if online_acc > baseline_acc:
    print("   → 이 실행에서는 방법 1이 조금 높다. 다만 시드나 에폭 수를 바꾸면 순서가 바뀔 수 있는 크기다")
else:
    print("   → 이 실행에서는 방법 1이 기준보다 오히려 낮다. 라벨 없는 데이터를 쓴다고 저절로 좋아지지 않는다")

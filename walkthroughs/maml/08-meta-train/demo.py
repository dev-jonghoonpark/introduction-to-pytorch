import maml
import torch
from maml import INNER_LR, INNER_STEPS, META_BATCH, META_ITERS, OUTER_LR, Regressor, meta_train

torch.set_num_threads(1)  # 스레드 수에 따라 소수점 끝자리가 달라지지 않게 고정한다

N_ITERS = 1000

print(
    "※ 완성본은 외부 루프를 5,000번 돈다(CPU에서 2분쯤). 이 demo는 1분 안에 끝나도록 1,000번으로 줄였다"
)
print(
    f"   META_ITERS = {META_ITERS:,} (환경 변수 QUICK=1 이면 100),  여기서는 meta_train(model, n_iters={N_ITERS:,})"
)
print(
    f"   한 번에 과제 {META_BATCH}개, 과제마다 내부 루프 {INNER_STEPS}걸음(학습률 {INNER_LR}), 외부 루프는 Adam(학습률 {OUTER_LR})"
)
print()

print(f"1) meta_train(model, n_iters={N_ITERS:,})")
torch.manual_seed(0)
model = Regressor()
before = [p.detach().clone() for p in model.parameters()]
history = meta_train(model, n_iters=N_ITERS)
print()

print("2) 돌려받은 손실 기록")
print(f"   길이 {len(history):,} (외부 루프 한 번에 값 하나)")
print(
    f"   처음 100회 평균 {sum(history[:100]) / 100:.4f}  →  마지막 100회 평균 {sum(history[-100:]) / 100:.4f}"
)
print(f"   처음 5개: {'  '.join(f'{v:.3f}' for v in history[:5])}")
print(f"   마지막 5개: {'  '.join(f'{v:.3f}' for v in history[-5:])}")
print("   → 한 번 한 번은 과제 25개가 무엇이었느냐에 따라 흔들린다. 그래서 100회 평균으로 본다")
change = max((p - q).abs().max().item() for p, q in zip(model.parameters(), before))
print(f"   그동안 모델 가중치 변화의 최댓값: {change:.4f}")
print(f"   그동안 과제를 {N_ITERS * META_BATCH:,}개 봤다. 같은 과제는 한 번도 다시 나오지 않았다")
print()

print(f"3) 1차 근사(FIRST_ORDER = True)로 같은 시드에서 {N_ITERS:,}번")
maml.FIRST_ORDER = True  # 실험용으로 모듈의 상수를 바꾼다
torch.manual_seed(0)
model_fo = Regressor()
history_fo = meta_train(model_fo, n_iters=N_ITERS)
print()
print("                              처음 100회   마지막 100회")
print(
    f"   2차 미분까지 (완성본)      {sum(history[:100]) / 100:9.4f}   {sum(history[-100:]) / 100:11.4f}"
)
print(
    f"   1차 근사 (FOMAML)          {sum(history_fo[:100]) / 100:9.4f}   {sum(history_fo[-100:]) / 100:11.4f}"
)
print(
    "   → 이 설정에서는 1차 근사도 학습은 되지만 같은 횟수에서 손실이 덜 줄었다 (시드 하나로 본 결과다)"
)

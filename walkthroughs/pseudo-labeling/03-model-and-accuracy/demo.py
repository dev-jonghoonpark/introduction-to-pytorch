import math

import torch
from pseudo_labeling import Net, accuracy, load_data, predict

from ptintro import set_seed

set_seed(0)
data = load_data()
model = Net()

print("1) Net: 이미지 한 묶음이 지나가며 바뀌는 모양")
x = data.x_train[:8]
h = model.features(x)
print(f"   입력                 {tuple(x.shape)}")
print(f"   features(합성곱 2층) {tuple(h.shape)}   ← 192채널 × 6 × 6 = {192 * 6 * 6:,}칸")
print(f"   classifier(FC 3층)   {tuple(model(x).shape)}          ← 이미지마다 클래스 10개의 점수(logit)")
n_feat = sum(p.numel() for p in model.features.parameters())
n_cls = sum(p.numel() for p in model.classifier.parameters())
print(f"   파라미터 수: features {n_feat:,} + classifier {n_cls:,} = {n_feat + n_cls:,}")
print(f"   ← 파라미터는 {n_feat + n_cls:,}개인데 정답이 있는 학습 이미지는 {len(data.x_train)}장이다")
print()

print("2) predict: 점수를 확률로 바꿔 돌려준다")
probs = predict(model, data.x_val)
print(f"   predict(model, x_val) → {tuple(probs.shape)}, 장치 {probs.device}")
print(f"   첫 이미지의 확률: {[round(p, 3) for p in probs[0].tolist()]}")
print(f"   행마다 합: 최소 {probs.sum(dim=1).min().item():.4f}, 최대 {probs.sum(dim=1).max().item():.4f}  ← 전부 1")
print()

print("3) 확률에서 두 가지를 꺼낸다: 예측 라벨(argmax)과 확신도(max)")
confidence, predicted = probs.max(dim=1)
print(f"   앞 8장의 예측 라벨: {predicted[:8].tolist()}")
print(f"   앞 8장의 확신도   : {[round(c, 3) for c in confidence[:8].tolist()]}")
print(f"   검증 1,000장의 평균 확신도 {confidence.mean().item():.3f}  ← 학습 전이라 10개 클래스에 거의 고르게(1/10) 나눠 준다")
print(f"   예측 라벨의 분포 (0~9): {torch.bincount(predicted, minlength=10).tolist()}  ← 몇 개 클래스에만 몰려 있다")
print()

print("4) accuracy: 학습하지 않은 모델의 정확도")
print(f"   검증 {accuracy(model, data.x_val, data.y_val):.2f}%   평가 {accuracy(model, data.x_test, data.y_test):.2f}%")
print("   ← 클래스가 10개이니 찍어도 10% 안팎이다. 여기가 출발점이다")
print()

print("5) predict 는 Dropout을 끄고(eval) 기울기 없이 계산한다")
again = predict(model, data.x_val)
print(f"   두 번 불렀을 때 결과의 최대 차이: {(probs - again).abs().max().item():.1e}  ← 같은 입력이면 같은 답")
print(f"   결과에 계산 그래프가 붙어 있나: requires_grad={probs.requires_grad}")
model.train()
with torch.no_grad():
    a, b = model(x).softmax(dim=1), model(x).softmax(dim=1)
print(f"   (비교) train 모드에서 같은 입력을 두 번 넣으면 최대 차이 {(a - b).abs().max().item():.3f}  ← Dropout 때문에 달라진다")
print()

print("6) 학습하지 않은 모델의 교차 엔트로피 손실")
loss = torch.nn.functional.cross_entropy(model.eval()(data.x_val), data.y_val)
print(f"   {loss.item():.4f}  (10개 중 아무거나 고르는 수준이면 ln 10 = {math.log(10):.4f})")

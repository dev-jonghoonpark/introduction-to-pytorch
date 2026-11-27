import copy

import torch
from pseudo_labeling import (
    Net,
    accuracy,
    load_data,
    make_loader,
    predict,
    pseudo_loss,
    train_one_epoch,
)

from ptintro import set_seed

set_seed(0)
data = load_data()

# 라벨 200장으로 10 에폭만 학습한 "덜 배운 모델"을 만든다 (4단계 demo의 앞 10 에폭과 같다)
start_model = Net()
optimizer = torch.optim.Adam(start_model.parameters(), lr=1e-3)
train_loader = make_loader(data.x_train, data.y_train, batch_size=128)
for epoch in range(10):
    train_one_epoch(start_model, optimizer, train_loader)

# 라벨 없는 데이터 앞 1,000장만 쓴다 (demo를 짧게 하려고 줄였다). truth 는 채점에만 쓴다
x, truth = data.x_unlabeled[:1000], data.y_unlabeled_true[:1000]
x_test, y_test = data.x_test[:2000], data.y_test[:2000]  # 평가도 앞 2,000장만

print("0) 준비: 라벨 200장으로 10 에폭 학습한 모델, 라벨 없는 이미지 1,000장")
probs = predict(start_model, x)
confidence, guess = probs.max(dim=1)
wrong = guess != truth
print(f"   모델의 예측이 실제 정답과 같은 비율: {(~wrong).float().mean().item() * 100:.1f}%  (맞은 것 {(~wrong).sum().item()}장, 틀린 것 {wrong.sum().item()}장)")
print(f"   평균 확신도: 맞은 것 {confidence[~wrong].mean().item():.3f}, 틀린 것 {confidence[wrong].mean().item():.3f}")
print(f"   평가 정확도(앞 2,000장): {accuracy(start_model, x_test, y_test):.2f}%")
print()

print("1) pseudo_loss(online=True): 지금 모델의 예측을 정답 자리에 넣은 교차 엔트로피")
start_model.eval()  # 직접 계산과 비교하려고 Dropout을 꺼 둔다
batch = [x[:256]]
loss = pseudo_loss(start_model, batch, online=True)
outputs = start_model(x[:256])
by_hand = torch.nn.functional.cross_entropy(outputs, outputs.argmax(dim=1))
print(f"   pseudo_loss(model, [이미지], online=True)       = {loss.item():.4f}")
print(f"   cross_entropy(outputs, outputs.argmax(dim=1))   = {by_hand.item():.4f}  ← 같은 계산")
print(f"   -log(가장 큰 확률)의 평균                       = {-outputs.softmax(dim=1).max(dim=1).values.log().mean().item():.4f}  ← 확신할수록 0에 가깝다")
true_loss = torch.nn.functional.cross_entropy(outputs, truth[:256])
print(f"   (비교) 실제 정답으로 잰 손실                    = {true_loss.item():.4f}  ← 틀린 예측이 있어서 더 크다")
print()

print("2) pseudo_loss(online=False): 미리 정해 둔 라벨을 정답 자리에 넣는다")
loss_fixed = pseudo_loss(start_model, [x[:256], guess[:256]], online=False)
print(f"   pseudo_loss(model, [이미지, 위에서 구한 예측], online=False) = {loss_fixed.item():.4f}  ← 1)과 같다. 라벨을 언제 만드느냐만 다르다")
print()


def train_on_unlabeled(labels, online, n_epochs):
    """start_model 의 복사본을 pseudo_loss 만으로 학습하며 에폭마다 상태를 찍는다."""
    set_seed(1)
    model = copy.deepcopy(start_model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    tensors = (x,) if online else (x, labels)
    loader = make_loader(*tensors, batch_size=250)
    print("   에폭   손실     1,000장 정확도   처음 틀린 답의 확률   평가 정확도   예측한 숫자의 가짓수")
    for epoch in range(n_epochs):
        model.train()
        for extra in loader:
            optimizer.zero_grad()
            loss = pseudo_loss(model, extra, online)
            loss.backward()
            optimizer.step()
        p = predict(model, x)
        acc = (p.argmax(dim=1) == truth).float().mean().item() * 100
        p_wrong = p[wrong, guess[wrong]].mean().item()  # 처음에 틀리게 답한 그 클래스의 확률
        kinds = len(p.argmax(dim=1).unique())
        print(f"   {epoch:3d}   {loss.item():.4f}      {acc:5.1f}%            {p_wrong:.3f}            {accuracy(model, x_test, y_test):5.2f}%          {kinds:2d}")
    return model


print("3) 모델의 예측 1,000개를 정답으로 고정하고 그것만으로 6 에폭 학습 (라벨 200장은 쓰지 않는다)")
print(f"   시작: 1,000장 정확도 {(~wrong).float().mean().item() * 100:.1f}%, 처음 틀린 답의 확률 {confidence[wrong].mean().item():.3f}")
model = train_on_unlabeled(guess, online=False, n_epochs=6)
after = predict(model, x).argmax(dim=1)
print(f"   처음 틀렸던 {wrong.sum().item()}장 가운데 정답으로 바뀐 것: {(after[wrong] == truth[wrong]).sum().item()}장")
print("   → 손실은 줄었지만 정확도는 처음과 거의 같다. 틀린 답은 대부분 그대로이고 그 답에 주는 확률만 올라갔다")
print()

print("4) (비교) 같은 1,000장에 실제 정답을 주면")
train_on_unlabeled(truth, online=False, n_epochs=6)
print("   → 정확도가 오른다. 3)과 다른 것은 정답 자리에 넣은 값뿐이다")
print()

print("5) 예측을 고정하지 않고 걸음마다 새로 구하면(online=True), 그것만으로 5 에폭")
train_on_unlabeled(None, online=True, n_epochs=5)
print("   → 손실은 0이 됐는데 정확도는 찍는 수준이다. 모든 이미지에 같은 숫자를 답하면 '자기 예측과 일치'는 완벽하기 때문이다")
print("   → 그래서 이 손실은 혼자 쓰지 않는다. 진짜 라벨의 손실에 더해서 쓴다 (8단계)")

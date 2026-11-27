import torch
from pseudo_labeling import EPOCHS, accuracy, load_data, predict, train_baseline

from ptintro import MODEL_DIR, set_seed

set_seed(0)
device = torch.device("cpu")
MODEL_DIR.mkdir(parents=True, exist_ok=True)  # fit 이 가중치를 저장할 폴더
data = load_data()

print(f"1) train_baseline: 라벨 200장만으로 {EPOCHS} 에폭 (줄이지 않은 전체 학습)")
model, test_acc = train_baseline(data, device)
print(f"   → 가중치 갱신 {EPOCHS * 2}번. 5 에폭마다 한 줄씩 찍힌다")
print()

print("2) fit 이 돌려준 모델은 마지막 에폭이 아니라 검증 정확도가 가장 높았던 시점의 것이다")
val_acc = accuracy(model, data.x_val, data.y_val)
print(f"   돌려받은 모델의 검증 정확도 {val_acc:.2f}%  ← 위 기록의 '최고'와 같다")
saved = torch.load(MODEL_DIR / "mnist_pseudo_baseline.pth", weights_only=True)
same = all(torch.equal(saved[k], v) for k, v in model.state_dict().items())
print(f"   models/mnist_pseudo_baseline.pth 에 저장된 가중치와 같은가: {same}")
print()

print("3) 기준 모델의 성적")
train_acc = accuracy(model, data.x_train, data.y_train)
print(f"   학습 200장 {train_acc:.2f}%   검증 1,000장 {val_acc:.2f}%   평가 10,000장 {test_acc:.2f}%")
wrong = round(len(data.x_test) * (100 - test_acc) / 100)
print(f"   평가 10,000장 가운데 {wrong:,}장을 틀린다")
print(f"   → 평가 정확도 {test_acc:.2f}%가 넘어야 할 선이다. 라벨 없는 58,800장은 아직 한 장도 쓰지 않았다")
print()

print("4) 숫자별 평가 정확도")
pred = predict(model, data.x_test).argmax(dim=1)
for cls in range(10):
    mask = data.y_test == cls
    acc = (pred[mask] == cls).float().mean().item() * 100
    print(f"   숫자 {cls}: {acc:6.2f}%  ({mask.sum().item():5,}장 중 {(pred[mask] != cls).sum().item():3d}장 틀림)")

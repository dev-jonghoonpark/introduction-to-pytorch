import torch
from pseudo_labeling import Net, accuracy, load_data, make_loader, train_one_epoch

from ptintro import set_seed

set_seed(0)
data = load_data()

print("1) make_loader: 라벨 데이터 200장을 128장씩 묶으면")
train_loader = make_loader(data.x_train, data.y_train, batch_size=128)
for i, (inputs, labels) in enumerate(train_loader):
    print(f"   배치 {i}: 이미지 {tuple(inputs.shape)}, 라벨 {tuple(labels.shape)}, 라벨 앞 10개 {labels[:10].tolist()}")
print(f"   → 한 에폭이 배치 {len(train_loader)}개, 곧 가중치를 {len(train_loader)}번 고치면 끝난다 (128 + 72 = 200)")
print("   → 라벨이 섞여 나온다 (shuffle=True). 섞지 않으면 첫 배치에 0~6만 들어간다")
print()

print("2) 텐서를 하나만 넘겨도 된다 (라벨 없는 데이터는 이미지뿐이다)")
unlabeled_loader = make_loader(data.x_unlabeled, batch_size=256)
batch = next(iter(unlabeled_loader))
print(f"   make_loader(x_unlabeled, batch_size=256) 의 배치: 길이 {len(batch)}인 리스트, batch[0] {tuple(batch[0].shape)}")
print(f"   배치 수 {len(unlabeled_loader)}개 (58,800 / 256 올림)  ← 라벨 데이터의 {len(unlabeled_loader) // len(train_loader)}배")
print()

print("3) train_one_epoch 를 15번 부른다 (에폭마다 정확도를 잰다)")
set_seed(0)
model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print("   에폭   학습 200장   검증 1,000장")
print(f"   학습 전   {accuracy(model, data.x_train, data.y_train):6.2f}%      {accuracy(model, data.x_val, data.y_val):6.2f}%")
for epoch in range(15):
    train_one_epoch(model, optimizer, train_loader)
    train_acc = accuracy(model, data.x_train, data.y_train)
    val_acc = accuracy(model, data.x_val, data.y_val)
    print(f"   {epoch:5d}     {train_acc:6.2f}%      {val_acc:6.2f}%")
print(f"   → 15 에폭 = 가중치 갱신 {15 * len(train_loader)}번")
print()

print("4) 학습 데이터와 검증 데이터의 정확도 차이")
print(f"   학습 200장 {train_acc:.2f}%  검증 1,000장 {val_acc:.2f}%  → 차이 {train_acc - val_acc:.2f}%p")
print("   ← 본 적 있는 200장은 거의 다 맞히지만 처음 보는 이미지는 그만큼 못 맞힌다")

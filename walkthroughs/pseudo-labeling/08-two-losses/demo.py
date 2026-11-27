import torch
from pseudo_labeling import (
    EPOCHS,
    Net,
    alpha_schedule,
    load_data,
    make_loader,
    pseudo_loss,
    train_one_epoch,
)

from ptintro import set_seed

set_seed(0)
data = load_data()
train_loader = make_loader(data.x_train, data.y_train, batch_size=128)
unlabeled_loader = make_loader(data.x_unlabeled, batch_size=256)

print("1) 두 로더를 zip 으로 묶으면 짧은 쪽에서 끝난다")
print(f"   라벨 데이터 로더: 배치 {len(train_loader)}개 (128장씩)   라벨 없는 데이터 로더: 배치 {len(unlabeled_loader)}개 (256장씩)")
pairs = list(zip(train_loader, unlabeled_loader))
print(f"   zip(train_loader, unlabeled_loader) → {len(pairs)}쌍")
for i, ((inputs, labels), extra) in enumerate(pairs):
    print(f"   걸음 {i}: 라벨 데이터 {tuple(inputs.shape)} + 라벨 {tuple(labels.shape)}  |  라벨 없는 데이터 {tuple(extra[0].shape)}")
used = sum(len(extra[0]) for _, extra in pairs)
print(f"   → 한 에폭에 쓰이는 라벨 없는 이미지는 {used}장, 전체 {len(data.x_unlabeled):,}장의 {used / len(data.x_unlabeled) * 100:.2f}%")
print("   → 로더가 에폭마다 다시 섞으므로 다음 에폭에는 다른 512장이 온다")
n_active = sum(alpha_schedule(e) > 0 for e in range(EPOCHS))
print(f"   → {EPOCHS} 에폭 가운데 alpha > 0 인 에폭은 {n_active}개다. 학습 전체에서 의사 라벨로 쓰이는 이미지는 많아야 {n_active} × {used} = {n_active * used:,}장")
print()


def trained_model(n_epochs):
    """라벨 데이터만으로 n_epochs 학습한 모델과 옵티마이저 (매번 같은 시드로 같은 모델을 만든다)"""
    set_seed(0)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(n_epochs):
        train_one_epoch(model, optimizer, train_loader)
    return model, optimizer


print("2) 한 걸음의 손실 = 라벨 데이터 손실 + alpha · 의사 라벨 손실 (라벨 데이터로 12 에폭 학습한 모델에서 잰다)")
model, _ = trained_model(12)
model.eval()  # 두 손실을 따로 재서 더해 보려고 Dropout을 꺼 둔다
(inputs, labels), extra = pairs[0]
label_loss = torch.nn.functional.cross_entropy(model(inputs), labels)
extra_loss = pseudo_loss(model, extra, online=True)
print(f"   라벨 데이터 손실 {label_loss.item():.4f}   의사 라벨 손실 {extra_loss.item():.4f}")
for alpha in (0.0, 0.2, 0.5, 1.0):
    print(f"   alpha={alpha:.1f}: {label_loss.item():.4f} + {alpha:.1f} × {extra_loss.item():.4f} = {(label_loss + alpha * extra_loss).item():.4f}")
print()

print("3) alpha=0 이면 라벨 없는 데이터 로더를 넘겨도 이전 단계와 똑같이 학습한다")
model_a, optimizer_a = trained_model(12)
torch.manual_seed(1)
train_one_epoch(model_a, optimizer_a, train_loader)
model_b, optimizer_b = trained_model(12)
torch.manual_seed(1)
train_one_epoch(model_b, optimizer_b, train_loader, unlabeled_loader, alpha=0.0)
diff = max((a - b).abs().max().item() for a, b in zip(model_a.parameters(), model_b.parameters()))
print(f"   train_one_epoch(model, optimizer, train_loader) 와 가중치의 최대 차이: {diff:.1e}")
print()

print("4) alpha=1 로 한 에폭: 가중치가 다르게 움직인다")
model_c, optimizer_c = trained_model(12)
torch.manual_seed(1)
train_one_epoch(model_c, optimizer_c, train_loader, unlabeled_loader, alpha=1.0, online=True)
diff = max((a - c).abs().max().item() for a, c in zip(model_a.parameters(), model_c.parameters()))
print(f"   alpha=0 으로 한 에폭 학습한 모델과 가중치의 최대 차이: {diff:.4f}")
print()

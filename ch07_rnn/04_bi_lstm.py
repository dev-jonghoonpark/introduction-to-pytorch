"""7.3 Bi-LSTM으로 MNIST 분류

28x28 손글씨 이미지를 "길이 28짜리 시퀀스(한 시점 = 픽셀 한 행 28개)"로 보고
양방향 LSTM(nn.LSTM(bidirectional=True))으로 숫자를 분류한다.
양방향일 때 은닉 상태와 출력의 shape이 어떻게 달라지는지 보여 준다.

실행: uv run python ch07_rnn/04_bi_lstm.py
"""

# %%
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from ptintro import DATA_DIR, epochs, get_device, set_seed, subset

set_seed(42)
device = get_device()
print(f"사용 장치: {device}")

# %%
# 데이터: MNIST. 이미지 한 장은 [1, 28, 28], 값은 0~1
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
train_set = datasets.MNIST(DATA_DIR, train=True, transform=transform, download=True)
test_set = datasets.MNIST(DATA_DIR, train=False, transform=transform, download=True)
train_set, test_set = subset(train_set, 2000), subset(test_set, 1000)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

sequence_length = 28  # 이미지의 행 수 = 시점 수
input_size = 28  # 한 행의 픽셀 수 = 시점마다 들어가는 특징 수


# %%
class BiLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        sequence_length: int,
        num_classes: int,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # bidirectional=True: 위→아래로 읽는 LSTM과 아래→위로 읽는 LSTM을 함께 돌린다.
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True, bidirectional=True
        )
        # 시점마다 두 방향의 은닉 상태가 이어 붙어 나오므로 출력 특징 수는 은닉 크기 * 2.
        # 모든 시점의 출력을 펼쳐서 분류한다.
        self.fc = nn.Linear(sequence_length * hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [배치, 시퀀스 길이(28행), 특징 수(28픽셀)]
        # 방향이 둘이라 초기 상태의 첫 차원이 층 수 * 2: [층 수 * 2, 배치, 은닉 크기]
        # (0으로 시작하는 것이 기본값이라 생략해도 결과는 같다.)
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size, device=x.device)
        # out: [배치, 시퀀스 길이, 은닉 크기 * 2] (앞쪽 절반이 정방향, 뒤쪽 절반이 역방향)
        out, _ = self.lstm(x, (h0, c0))
        out = out.reshape(out.size(0), -1)  # [배치, 시퀀스 길이 * 은닉 크기 * 2]
        return self.fc(out)  # [배치, 클래스 수]


model = BiLSTM(
    input_size=input_size,
    hidden_size=12,
    num_layers=2,
    sequence_length=sequence_length,
    num_classes=10,
).to(device)
print(model)

# %%
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)


def to_sequence(images: torch.Tensor) -> torch.Tensor:
    """[배치, 1, 28, 28] 이미지에서 채널 차원을 없애 [배치, 28, 28] 시퀀스로 만든다."""
    return images.squeeze(1)


@torch.no_grad()
def accuracy(loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = to_sequence(images).to(device), labels.to(device)
        predicted = model(images).argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return 100 * correct / total


# %%
# 교재는 51 에폭을 돌리지만 5 에폭이면 테스트 정확도가 충분히 올라와서 줄였다.
num_epochs = epochs(5)
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = to_sequence(images).to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    print(
        f"[에폭 {epoch}] 학습 손실: {running_loss / total:.4f}  "
        f"학습 정확도: {100 * correct / total:.2f}%  테스트 정확도: {accuracy(test_loader):.2f}%"
    )

# %%
print(
    f"최종 학습 정확도: {accuracy(train_loader):.1f}%  테스트 정확도: {accuracy(test_loader):.1f}%"
)

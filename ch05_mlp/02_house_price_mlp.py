"""5.1.2 집값 예측 MLP

정규화된 특징 13개로 집값(Price)을 예측하는 다층 퍼셉트론을 학습한다.
CSV → Dataset/DataLoader → 학습/평가 분할 → 미니배치 학습 → RMSE 평가까지
표 형식 데이터 회귀의 전체 흐름을 보여준다.

실행: uv run python ch05_mlp/02_house_price_mlp.py
"""

# %%
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ptintro import DATA_DIR, epochs, get_device, save_fig, set_seed

set_seed(42)
device = get_device()
print(f"장치: {device}")

# %%
# 데이터 읽기. 첫 열은 인덱스, x1~x13은 0~1로 정규화된 특징, Price가 목표값이다.
df = pd.read_csv(DATA_DIR / "reg.csv", index_col=0)
print(df.head())

X = df.drop(columns="Price").to_numpy()
Y = df["Price"].to_numpy().reshape(-1, 1)  # 모델 출력 (N, 1)과 모양을 맞춘다
print(f"X: {X.shape}, Y: {Y.shape}")


# %%
# 넘파이 배열을 텐서로 바꿔 한 샘플씩 꺼내 주는 Dataset
class TensorData(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = torch.as_tensor(x_data, dtype=torch.float32)
        self.y_data = torch.as_tensor(y_data, dtype=torch.float32)

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return len(self.y_data)


# 교재가 기준으로 삼은 논문을 따라 학습:평가 = 5:5로 나눈다.
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.5, random_state=42)

trainset = TensorData(X_train, Y_train)
testset = TensorData(X_test, Y_test)
trainloader = DataLoader(trainset, batch_size=32, shuffle=True)
testloader = DataLoader(testset, batch_size=32, shuffle=False)
print(f"학습 {len(trainset)}개, 평가 {len(testset)}개")


# %%
# 모델: 13 → 50 → 30 → 1. 드롭아웃은 은닉층에만 쓰고 출력층에는 쓰지 않는다.
class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(13, 50)
        self.fc2 = nn.Linear(50, 30)
        self.fc3 = nn.Linear(30, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(self.relu(self.fc2(x)))
        # 교재는 출력에도 ReLU를 씌우지만, 회귀 출력은 그대로 내보내는 것이 일반적이라 뺐다.
        # (출력 ReLU는 초기값이 음수 쪽에 걸리면 기울기가 0이 되어 학습이 멈출 수 있다.)
        return self.fc3(x)


model = Regressor().to(device)
criterion = nn.MSELoss()
# weight_decay는 L2 정규화의 세기다.
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-7)

# %%
# 학습
num_epochs = epochs(400, quick=20)
loss_history = []
for epoch in range(num_epochs):
    model.train()  # 드롭아웃을 켠다
    running_loss = 0.0
    for inputs, values in trainloader:
        inputs, values = inputs.to(device), values.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, values)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    loss_history.append(running_loss / len(trainloader))
    if (epoch + 1) % 50 == 0 or epoch == 0:
        print(f"에폭 {epoch + 1:3d}: 학습 손실(MSE) {loss_history[-1]:.5f}")

# %%
plt.figure(figsize=(6, 4))
plt.plot(loss_history)
plt.title("Training loss")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.yscale("log")
save_fig("ch05", "02_house_price_loss")


# %%
# 평가: 전체 예측을 모아 RMSE를 계산한다.
# eval()로 드롭아웃을 끄지 않으면 평가할 때도 노드가 무작위로 빠져 값이 흔들린다.
def evaluate(model, dataloader):
    model.eval()
    predictions, actual = [], []
    with torch.no_grad():
        for inputs, values in dataloader:
            predictions.append(model(inputs.to(device)).cpu())
            actual.append(values)
    predictions, actual = torch.cat(predictions), torch.cat(actual)
    rmse = torch.sqrt(torch.mean((predictions - actual) ** 2)).item()
    return rmse, predictions, actual


train_rmse, _, _ = evaluate(model, trainloader)
test_rmse, test_pred, test_actual = evaluate(model, testloader)
print(f"학습 RMSE: {train_rmse:.4f}")
print(f"평가 RMSE: {test_rmse:.4f}")

# 기준선: 항상 학습 데이터의 평균 집값으로 답하는 경우
baseline = torch.sqrt(torch.mean((trainset.y_data.mean() - testset.y_data) ** 2)).item()
print(f"평균값 예측 기준선 RMSE: {baseline:.4f}")

# %%
# 예측값과 실제값 산점도. 대각선에 가까울수록 잘 맞춘 것이다.
plt.figure(figsize=(5, 5))
plt.scatter(test_actual.numpy(), test_pred.numpy(), s=12, alpha=0.6)
plt.plot([0, 1], [0, 1], "r--")
plt.xlabel("actual price (normalized)")
plt.ylabel("predicted price")
plt.title(f"Test set (RMSE {test_rmse:.3f})")
save_fig("ch05", "02_house_price_prediction")

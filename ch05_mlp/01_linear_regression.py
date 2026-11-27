"""5.1.1 선형 회귀

y = 2x + 잡음 으로 만든 점 5개에 nn.Linear(1, 1) 하나짜리 모델을 맞춘다.
모델 정의 → 손실 함수 → 옵티마이저 → 학습 루프라는 PyTorch 학습의 기본 뼈대를 보여주고,
학습 곡선과 적합된 직선을 그림으로 저장한다.

실행: uv run python ch05_mlp/01_linear_regression.py
"""

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn

from ptintro import epochs, save_fig, set_seed

set_seed(42)

# %%
# 데이터: x = 0..4, y = 2x + [0, 1) 균등 잡음. nn.Linear는 (샘플 수, 특징 수) 모양을 받는다.
x = torch.arange(5, dtype=torch.float32).unsqueeze(1)  # (5, 1)
y = 2 * x + torch.rand(5, 1)


# %%
# 모델: 입력 1개 → 출력 1개인 선형 층 하나. y_hat = w * x + b
class LinearRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1, bias=True)

    def forward(self, x):
        return self.fc(x)


model = LinearRegressor()
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

# %%
# 학습 루프. 데이터가 5개뿐이라 배치로 나누지 않고 매번 전체를 넣는다.
# 학습률이 1e-3으로 작아서 1,000번 돌려도 완전히 수렴하지는 않는다(교재 설정 그대로).
num_epochs = epochs(1000, quick=200)
loss_stack = []
for epoch in range(num_epochs + 1):
    optimizer.zero_grad()  # 이전 단계의 기울기를 지운다
    y_hat = model(x)
    loss = criterion(y_hat, y)
    loss.backward()  # 기울기 계산
    optimizer.step()  # 가중치 갱신
    loss_stack.append(loss.item())

    if epoch % 100 == 0:
        print(f"에폭 {epoch:4d}: 손실 {loss.item():.4f}")

# %%
# 학습된 파라미터 확인. 잡음의 평균이 0.5이므로 w는 2, b는 0.5 근처가 정답이다.
w, b = model.fc.weight.item(), model.fc.bias.item()
print(f"학습된 직선: y = {w:.3f} x + {b:.3f}")

# 해석적 최소제곱 해와 비교한다.
design = torch.cat([x, torch.ones_like(x)], dim=1)
solution = torch.linalg.lstsq(design, y).solution.squeeze()
print(f"최소제곱 해: y = {solution[0].item():.3f} x + {solution[1].item():.3f}")

# %%
# 예측에는 기울기가 필요 없으므로 no_grad로 감싼다.
model.eval()
with torch.no_grad():
    y_hat = model(x)

plt.figure(figsize=(10, 4))
plt.subplot(121)
plt.plot(loss_stack)
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.title("Training loss")
plt.subplot(122)
plt.plot(x.numpy(), y.numpy(), ".b", label="ground truth")
plt.plot(x.numpy(), y_hat.numpy(), "r-", label="prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.title("Fitted line")
save_fig("ch05", "01_linear_regression")

"""7.2.2 LSTM으로 KOSPI 종가 예측

01_vanilla_rnn.py와 같은 문제를 nn.LSTM으로 푼다.
기본 RNN과 달라지는 점은 은닉 상태(h) 말고 셀 상태(c)가 하나 더 있다는 것뿐이다.
데이터 준비·학습·그림 코드는 _common.py에 있다.

실행: uv run python ch07_rnn/02_lstm.py
"""

# %%
import torch
from _common import evaluate, load_kospi, plot_loss, plot_prediction, train
from torch import nn

from ptintro import epochs, get_device, set_seed

SEQUENCE_LENGTH = 5  # 직전 며칠을 보고 다음 날을 맞힐지
N_TRAIN = 200  # 앞쪽 윈도 200개로 학습하고 나머지로 테스트한다
HIDDEN_SIZE = 8  # 은닉 상태와 셀 상태의 크기
NUM_LAYERS = 2  # LSTM을 몇 층 쌓을지
NUM_EPOCHS = 300


# %%
# 모델
class LSTM(nn.Module):
    """직전 며칠의 특징 [배치, 시퀀스 길이, 특징 수] → 다음 날 종가 [배치, 1]"""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, sequence_length: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True: 입력 [배치, 시퀀스 길이, 특징 수]
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size * sequence_length, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [배치, 시퀀스 길이, 특징 수]
        # LSTM은 상태가 두 개다. 은닉 상태 h0와 셀 상태 c0, 둘 다 [층 수, 배치, 은닉 크기].
        # 튜플 (h0, c0)로 넘기며, 생략하면 둘 다 0으로 시작한다.
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        # out: 마지막 층의 모든 시점 은닉 상태 [배치, 시퀀스 길이, 은닉 크기]
        # 두 번째 반환값은 (hn, cn) 튜플이다(여기서는 쓰지 않는다).
        out, (_hn, _cn) = self.lstm(x, (h0, c0))
        out = out.reshape(out.size(0), -1)  # [배치, 시퀀스 길이 * 은닉 크기]
        return self.fc(out)  # [배치, 1]


# %%
def main() -> None:
    set_seed(42)
    device = get_device()
    print(f"사용 장치: {device}")

    # 데이터: 직전 SEQUENCE_LENGTH 일의 특징 4개 → 다음 날 종가
    data = load_kospi(SEQUENCE_LENGTH, N_TRAIN)
    print(f"학습 x: {tuple(data.x_train.shape)}, y: {tuple(data.y_train.shape)}")
    print(f"테스트 x: {tuple(data.x_test.shape)}, y: {tuple(data.y_test.shape)}")

    model = LSTM(data.input_size, HIDDEN_SIZE, NUM_LAYERS, SEQUENCE_LENGTH).to(device)
    print(model)

    # 학습: MSE 손실 + Adam(lr=1e-3), 배치 크기 20
    losses = train(model, data, device, num_epochs=epochs(NUM_EPOCHS, quick=20))
    plot_loss(losses, "02_lstm")

    # 평가: 학습에 쓰지 않은 뒤쪽 구간(테스트)의 오차를 따로 본다
    result = evaluate(model, data, device)
    plot_prediction(result, "02_lstm")


if __name__ == "__main__":
    main()

"""7.1 기본 순환 신경망(Vanilla RNN)으로 KOSPI 종가 예측

직전 5일의 시가·고가·저가·거래량을 nn.RNN에 넣어 다음 날 종가를 예측한다.
시계열을 윈도로 잘라 [배치, 시퀀스 길이, 특징 수] 텐서로 만드는 방법과
nn.RNN의 입출력 shape, 은닉 상태 초기화를 보여 준다.
데이터 준비·학습·그림 코드는 02(LSTM), 03(GRU)과 같아서 _common.py에 있다.

실행: uv run python ch07_rnn/01_vanilla_rnn.py
"""

# %%
import torch
from _common import evaluate, load_kospi, plot_loss, plot_prediction, train
from torch import nn

from ptintro import epochs, get_device, set_seed

SEQUENCE_LENGTH = 5  # 직전 며칠을 보고 다음 날을 맞힐지
N_TRAIN = 200  # 앞쪽 윈도 200개로 학습하고 나머지로 테스트한다
HIDDEN_SIZE = 8  # 은닉 상태의 크기
NUM_LAYERS = 2  # RNN을 몇 층 쌓을지
NUM_EPOCHS = 300  # 교재(301 에폭)와 같은 수준


# %%
# 모델
class VanillaRNN(nn.Module):
    """직전 며칠의 특징 [배치, 시퀀스 길이, 특징 수] → 다음 날 종가 [배치, 1]"""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, sequence_length: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True: 입력을 [배치, 시퀀스 길이, 특징 수] 로 받는다
        # (기본값 False면 [시퀀스 길이, 배치, 특징 수]).
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        # 모든 시점의 출력을 이어 붙여 종가 1개를 만든다.
        # 교재는 뒤에 Sigmoid를 붙이지만, 스케일러를 학습 구간으로만 fit 하면 테스트 구간의
        # 정답이 0~1 밖으로 나갈 수 있으므로 출력 범위를 제한하지 않는다.
        self.fc = nn.Linear(hidden_size * sequence_length, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [배치, 시퀀스 길이, 특징 수]
        # 초기 은닉 상태 h0: [층 수, 배치, 은닉 크기]. batch_first=True여도 은닉 상태는
        # 배치가 두 번째 차원이다. 0으로 채우는 것이 기본값이라 생략해도 결과는 같다.
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        # out: 마지막 층의 모든 시점 은닉 상태 [배치, 시퀀스 길이, 은닉 크기]
        # hn : 각 층의 마지막 시점 은닉 상태 [층 수, 배치, 은닉 크기] (여기서는 쓰지 않는다)
        out, _hn = self.rnn(x, h0)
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

    model = VanillaRNN(data.input_size, HIDDEN_SIZE, NUM_LAYERS, SEQUENCE_LENGTH).to(device)
    print(model)

    # 학습: MSE 손실 + Adam(lr=1e-3), 배치 크기 20
    losses = train(model, data, device, num_epochs=epochs(NUM_EPOCHS, quick=20))
    plot_loss(losses, "01_vanilla_rnn")

    # 평가: 학습에 쓰지 않은 뒤쪽 구간(테스트)의 오차를 따로 본다
    result = evaluate(model, data, device)
    plot_prediction(result, "01_vanilla_rnn")


if __name__ == "__main__":
    main()

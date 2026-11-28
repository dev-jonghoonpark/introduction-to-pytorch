"""7.1 기본 순환 신경망(Vanilla RNN)으로 KOSPI 종가 예측

직전 5일의 시가·고가·저가·거래량을 nn.RNN에 넣어 다음 날 종가를 예측한다.
시계열을 윈도로 잘라 [배치, 시퀀스 길이, 특징 수] 텐서로 만드는 방법과
nn.RNN의 입출력 shape, 은닉 상태 초기화를 보여 준다.
데이터 준비·학습·그림 코드는 02(LSTM), 03(GRU)과 같아서 _common.py에 있다.

실행: uv run python ch07_rnn/01_vanilla_rnn.py
"""

# %%
from torch import nn


# %%
# 모델
class VanillaRNN(nn.Module):
    """직전 며칠의 특징 [배치, 시퀀스 길이, 특징 수] → 다음 날 종가 [배치, 1]"""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        # batch_first=True: 입력을 [배치, 시퀀스 길이, 특징 수] 로 받는다
        # (기본값 False면 [시퀀스 길이, 배치, 특징 수]).
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)

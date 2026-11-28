"""7.2.2 LSTM으로 KOSPI 종가 예측

01_vanilla_rnn.py와 같은 문제를 nn.LSTM으로 푼다.
기본 RNN과 달라지는 점은 은닉 상태(h) 말고 셀 상태(c)가 하나 더 있다는 것뿐이다.
데이터 준비·학습·그림 코드는 _common.py에 있다.

실행: uv run python ch07_rnn/02_lstm.py
"""

# %%
from torch import nn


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

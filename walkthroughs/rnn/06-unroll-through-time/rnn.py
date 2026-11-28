"""7.1 기본 순환 신경망(Vanilla RNN)으로 KOSPI 종가 예측

직전 5일의 시가·고가·저가·거래량을 nn.RNN에 넣어 다음 날 종가를 예측한다.
시계열을 윈도로 잘라 [배치, 시퀀스 길이, 특징 수] 텐서로 만드는 방법과
nn.RNN의 입출력 shape, 은닉 상태 초기화를 보여 준다.
데이터 준비·학습·그림 코드는 02(LSTM), 03(GRU)과 같아서 _common.py에 있다.

실행: uv run python ch07_rnn/01_vanilla_rnn.py
"""

# %%
import torch
from torch import nn


# %%
# 모델
class VanillaRNN(nn.Module):
    """직전 며칠의 특징 [배치, 시퀀스 길이, 특징 수] → 다음 날 종가 [배치, 1]"""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True: 입력을 [배치, 시퀀스 길이, 특징 수] 로 받는다
        # (기본값 False면 [시퀀스 길이, 배치, 특징 수]).
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [배치, 시퀀스 길이, 특징 수]
        # 초기 은닉 상태 h0: [층 수, 배치, 은닉 크기]. batch_first=True여도 은닉 상태는
        # 배치가 두 번째 차원이다. 0으로 채우는 것이 기본값이라 생략해도 결과는 같다.
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        # out: 마지막 층의 모든 시점 은닉 상태 [배치, 시퀀스 길이, 은닉 크기]
        # hn : 각 층의 마지막 시점 은닉 상태 [층 수, 배치, 은닉 크기] (여기서는 쓰지 않는다)
        out, _hn = self.rnn(x, h0)
        return out

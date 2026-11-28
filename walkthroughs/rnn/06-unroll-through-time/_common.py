"""7장 시계열 예제(01~03)가 함께 쓰는 코드: KOSPI 데이터 준비, 학습, 평가, 그림.

RNN / LSTM / GRU 예제는 모델만 다르고 나머지가 같아서 여기에 모았다.
직접 실행하는 파일이 아니다.
"""

# %%
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from ptintro import DATA_DIR

FEATURES = ["Open", "High", "Low", "Volume"]  # 입력: 시가, 고가, 저가, 거래량
TARGET = "Close"  # 정답: 종가


# %%
# 데이터
def read_kospi() -> tuple[np.ndarray, np.ndarray]:
    """kospi.csv를 읽어 날짜순의 입력 x [날 수, 특징 수] 와 정답 y [날 수, 1] 을 돌려준다."""
    df = pd.read_csv(DATA_DIR / "kospi.csv")
    x = df[FEATURES].to_numpy(dtype=np.float64)
    y = df[[TARGET]].to_numpy(dtype=np.float64)
    return x, y


def make_windows(x: np.ndarray, y: np.ndarray, sequence_length: int):
    """직전 ``sequence_length`` 일의 특징으로 그다음 날의 정답을 맞히는 (입력, 정답) 쌍을 만든다.

    i번째 샘플: 입력 x[i : i+L] (L일 치), 정답 y[i+L] (바로 다음 날)
    """
    x_seq = np.stack([x[i : i + sequence_length] for i in range(len(x) - sequence_length)])
    y_seq = y[sequence_length:]
    # float32 텐서로 변환. x: [샘플 수, 시퀀스 길이, 특징 수], y: [샘플 수, 1]
    return (
        torch.tensor(x_seq, dtype=torch.float32),
        torch.tensor(y_seq, dtype=torch.float32).view(-1, 1),
    )


@dataclass
class KospiData:
    x_train: torch.Tensor  # [학습 샘플 수, 시퀀스 길이, 특징 수]
    y_train: torch.Tensor  # [학습 샘플 수, 1]
    x_test: torch.Tensor
    y_test: torch.Tensor
    y_scaler: MinMaxScaler  # 예측값을 원래 지수 단위로 되돌릴 때 쓴다

    @property
    def input_size(self) -> int:
        return self.x_train.size(2)


def load_kospi(sequence_length: int = 5, n_train: int = 200) -> KospiData:
    """kospi.csv를 윈도로 자르고, 시간 순서대로 앞쪽 ``n_train`` 개는 학습용, 나머지는 테스트용으로 나눈다."""
    x, y = read_kospi()

    # 값을 0~1로 맞춘다. 스케일러는 학습 구간의 날짜로만 fit 한다(교재는 전체 데이터로 fit 해서
    # 테스트 구간의 최댓값·최솟값이 학습에 새어 들어간다). 학습 샘플 n_train 개가 쓰는 날짜는
    # 앞의 n_train + sequence_length 일이다. 그래서 테스트 구간 값은 0~1을 벗어날 수 있다.
    n_train_rows = n_train + sequence_length
    x_scaler = MinMaxScaler().fit(x[:n_train_rows])
    y_scaler = MinMaxScaler().fit(y[:n_train_rows])
    x = x_scaler.transform(x)
    y = y_scaler.transform(y)

    x_seq, y_seq = make_windows(x, y, sequence_length)
    # 시계열이므로 섞지 않고 시간 순서대로 앞은 학습, 뒤는 테스트
    return KospiData(
        x_train=x_seq[:n_train],
        y_train=y_seq[:n_train],
        x_test=x_seq[n_train:],
        y_test=y_seq[n_train:],
        y_scaler=y_scaler,
    )

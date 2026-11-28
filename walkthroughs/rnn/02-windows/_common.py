"""7장 시계열 예제(01~03)가 함께 쓰는 코드: KOSPI 데이터 준비, 학습, 평가, 그림.

RNN / LSTM / GRU 예제는 모델만 다르고 나머지가 같아서 여기에 모았다.
직접 실행하는 파일이 아니다.
"""

# %%
import numpy as np
import pandas as pd
import torch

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

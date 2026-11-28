"""7장 시계열 예제(01~03)가 함께 쓰는 코드: KOSPI 데이터 준비, 학습, 평가, 그림.

RNN / LSTM / GRU 예제는 모델만 다르고 나머지가 같아서 여기에 모았다.
직접 실행하는 파일이 아니다.
"""

# %%
import numpy as np
import pandas as pd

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

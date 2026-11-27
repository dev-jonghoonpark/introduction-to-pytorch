"""12.2 은닉 유체 메카니즘(HFM) - 데이터 불러오기

원기둥 뒤 2차원 유동 데이터(.mat)를 읽어 학습용 텐서로 바꾼다.
학습에는 좌표 (t, x, y) 와 농도 c 만 쓰고, 속도 u, v 와 압력 p 는 평가 때 정답으로만 쓴다.

이 파일은 train.py / evaluation.py 가 불러 쓰는 모듈이다. 단독 실행하면 데이터 요약을 출력한다.
실행: uv run python ch12_scientific/hfm/mat_to_numpy.py
"""

from pathlib import Path

import numpy as np
import scipy.io
import torch

from ptintro import DATA_DIR

DATA_PATH = DATA_DIR / "hfm" / "Cylinder2D_flower.mat"

MISSING_MESSAGE = """데이터 파일이 없습니다: {path}
  - 교재 예제 코드의 HFM/data/Cylinder2D_flower.mat (축소판, 약 44MB)을 위 경로로 복사하세요.
  - 원본 데이터(약 916MB)는 논문 저자가 공개한 폴더에서 받을 수 있습니다:
    https://drive.google.com/drive/folders/1mrJzBi1_IhbVebjeJ0qIo5dEx3f7xrQi"""


def load_mat(path: Path = DATA_PATH) -> dict[str, np.ndarray]:
    """.mat 파일을 읽어 모든 물리량을 (N, T) 배열로 맞춰 돌려준다. N: 공간 점 수, T: 시간 스냅숏 수."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(MISSING_MESSAGE.format(path=path))
    mat = scipy.io.loadmat(path)

    t_star, x_star, y_star = mat["t_star"], mat["x_star"], mat["y_star"]  # (T, 1), (N, 1), (N, 1)
    n_time, n_points = t_star.shape[0], x_star.shape[0]
    # 축소판 데이터는 스냅숏이 시간 순서로 들어 있지 않다. 시간 순으로 정렬해 둔다.
    order = np.argsort(t_star[:, 0])
    return {
        "T": np.tile(t_star[order].T, (n_points, 1)),  # (N, T)
        "X": np.tile(x_star, (1, n_time)),
        "Y": np.tile(y_star, (1, n_time)),
        "C": mat["C_star"][:, order],  # 농도 (관측값)
        "U": mat["U_star"][:, order],  # x 방향 속도 (숨은 값)
        "V": mat["V_star"][:, order],  # y 방향 속도 (숨은 값)
        "P": mat["P_star"][:, order],  # 압력 (숨은 값)
    }


def load_data(path: Path = DATA_PATH, num_samples: int = 100_000, seed: int = 0):
    """학습 데이터를 만든다.

    반환값
    - txy_data (num_samples·T, 3), c_data (num_samples·T, 1): 농도 관측 지점과 농도
    - txy_eqns (num_samples·T, 3): 지배 방정식의 잔차를 계산할 지점(정답이 필요 없다)
    - fields: load_mat() 의 결과 (평가용)
    """
    fields = load_mat(path)
    n_points, n_time = fields["T"].shape
    num_samples = min(num_samples, n_points)
    rng = np.random.default_rng(seed)

    def pick(names):
        idx = rng.choice(n_points, num_samples, replace=False)  # 공간 점을 뽑고, 시간은 모두 쓴다
        columns = [fields[name][idx].reshape(-1, 1) for name in names]
        return torch.tensor(np.concatenate(columns, axis=1), dtype=torch.float32)

    data = pick(["T", "X", "Y", "C"])
    txy_data, c_data = data[:, :3], data[:, 3:]
    txy_eqns = pick(["T", "X", "Y"])

    print(f"시간 스냅숏 {n_time}개, 공간 점 {n_points:,}개 중 {num_samples:,}개 사용")
    return txy_data, c_data, txy_eqns, fields


def snapshot(fields: dict[str, np.ndarray], index: int):
    """index 번째 시각의 입력 (N, 3) 과 정답 (N, 4: c, u, v, p) 을 돌려준다."""
    inputs = np.stack([fields[k][:, index] for k in ("T", "X", "Y")], axis=1)
    targets = np.stack([fields[k][:, index] for k in ("C", "U", "V", "P")], axis=1)
    return (
        torch.tensor(inputs, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32),
    )


if __name__ == "__main__":
    fields = load_mat()
    for name, values in fields.items():
        print(f"{name}: shape={values.shape}, 범위=[{values.min():.3f}, {values.max():.3f}]")

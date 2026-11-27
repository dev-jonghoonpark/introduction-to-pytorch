import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from mat_to_numpy import DATA_PATH, load_mat

from ptintro import ROOT

image_dir = Path(os.environ["IMAGE_DIR"])
image_dir.mkdir(parents=True, exist_ok=True)

print("1) .mat 파일을 그대로 열어 보면")
mat = scipy.io.loadmat(DATA_PATH)
print(f"   파일: {DATA_PATH.relative_to(ROOT)}  ({DATA_PATH.stat().st_size / 1e6:.0f}MB)")
notes = {
    "t_star": "시각",
    "x_star": "점의 x 좌표",
    "y_star": "점의 y 좌표",
    "C_star": "농도 c",
    "U_star": "x 방향 속도 u",
    "V_star": "y 방향 속도 v",
    "P_star": "압력 p",
}
for name, note in notes.items():
    print(f"   {name}: {mat[name].shape!s:13s} ← {note}")
n_points, n_time = mat["C_star"].shape
print(f"   → 공간 점 N = {n_points:,}개, 시각 T = {n_time}개. 물리량은 (N, T) = (점, 시각) 표다")
print(f"   → 좌표는 따로 떨어져 있다. 시각은 {n_time}개, x 와 y 는 점마다 하나씩")
print()

print("2) 시각이 순서대로 들어 있지 않다")
print(f"   파일 속 t_star      : {mat['t_star'][:, 0].round(2).tolist()}")
order = np.argsort(mat["t_star"][:, 0])
print(
    f"   np.argsort(t_star)  : {order.tolist()}  ← 시간 순으로 읽으려면 열을 이 순서로 골라야 한다"
)
print()

print("3) load_mat(): 일곱 배열을 모두 (N, T) 로 맞추고 시간 순으로 정렬한다")
fields = load_mat()
for name, values in fields.items():
    print(f"   {name}: {values.shape}  범위 [{values.min():7.3f}, {values.max():7.3f}]")
print(f"   T 의 첫 행(시각 {n_time}개): {fields['T'][0].round(2).tolist()}")
print(f"   시각 간격             : {np.diff(fields['T'][0]).round(2).tolist()}  ← 고르지 않다")
print()

print("4) 표 읽는 법: [i, j] 칸 = i번째 점의 j번째 시각")
i = 1000
print(
    f"   점 {i} 의 위치  X[{i}] = {fields['X'][i, 0]:.3f} (모든 시각에서 같다: {np.ptp(fields['X'][i]) == 0})"
)
print(
    f"                  Y[{i}] = {fields['Y'][i, 0]:.3f} (모든 시각에서 같다: {np.ptp(fields['Y'][i]) == 0})"
)
print(f"   점 {i} 의 농도  C[{i}] = {fields['C'][i].round(3).tolist()}")
print("   → 점은 제자리에 있고, 그 자리에서 잰 값이 시각마다 달라진다")
print()

print("5) 점들이 놓인 자리 (10개 중 1개만 그림)")
x, y = fields["X"][::10, 0], fields["Y"][::10, 0]
plt.figure(figsize=(6, 5))
plt.scatter(x, y, s=1)
plt.gca().set_aspect("equal")
plt.xlabel("x")
plt.ylabel("y")
plt.title(f"{len(x):,} of {n_points:,} measurement points")
plt.savefig(image_dir / "points.png", dpi=100, bbox_inches="tight")
plt.close()
print("[[image:points]]")
print(
    f"   x 좌표가 서로 다른 값 {np.unique(fields['X'][:, 0]).size:,}가지, y 좌표 {np.unique(fields['Y'][:, 0]).size:,}가지"
)
print("   → 바둑판(격자)이 아니다. 꽃잎 모양 영역 안에 점이 흩어져 있다")

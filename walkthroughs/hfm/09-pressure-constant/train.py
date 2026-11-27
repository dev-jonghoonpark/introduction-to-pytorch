"""12.2 은닉 유체 메카니즘(HFM, Hidden Fluid Mechanics) - 학습

원기둥 뒤로 흐르는 유동에서 "농도 c 만 관측"하고, 나비에-스토크스 방정식을 손실에 넣어
관측하지 않은 속도 (u, v) 와 압력 p 까지 추정하는 물리 정보 신경망(PINN)을 학습한다.
손실 = 농도 데이터 오차 + 지배 방정식 잔차. u, v, p 의 정답은 학습에 쓰지 않는다.

실행: uv run python ch12_scientific/hfm/train.py
      uv run python ch12_scientific/hfm/train.py --iterations 5000 --resume   (이어서 학습)
"""

# %%
import torch
from utils import PINN


# %%
def build_model(txy_data, device, resume_path=None):
    """PINN 을 만든다. 입력 정규화 통계는 학습 데이터에서 구해 모델 안(buffer)에 넣어 둔다."""
    model = PINN(mean=txy_data.mean(dim=0), std=txy_data.std(dim=0)).to(device)
    if resume_path is not None:
        model.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print(f"가중치를 불러왔다: {resume_path}")
    return model


def random_batch(*tensors, batch_size):
    """같은 길이의 텐서들에서 같은 무작위 행을 batch_size 개 뽑는다."""
    idx = torch.randint(len(tensors[0]), (batch_size,), device=tensors[0].device)
    return [t[idx] for t in tensors]


# %%
def data_loss(model, txy, c_true):
    """데이터 손실: 관측한 농도와 예측한 농도(출력의 첫 열)의 평균제곱오차."""
    c_pred = model(txy)[:, 0:1]
    return torch.mean((c_pred - c_true) ** 2)

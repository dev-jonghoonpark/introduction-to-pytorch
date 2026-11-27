"""12.2 은닉 유체 메카니즘(HFM) - 모델과 물리 법칙

물리 정보 신경망(PINN): 입력 (t, x, y) → 출력 (c, u, v, p) 인 MLP.
출력을 입력으로 미분해 나비에-스토크스 방정식의 잔차를 만들고, 그 잔차를 손실로 쓴다.

이 파일은 train.py / evaluation.py 가 불러 쓰는 모듈이다.
실행(학습): uv run python ch12_scientific/hfm/train.py
"""

import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

LAYERS = [3] + 10 * [200] + [4]  # 교재와 같은 크기: 은닉층 10개 × 200 노드


def _linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    # 가중치 정규화는 초기화 "뒤에" 씌워야 초기화한 값이 크기(g)·방향(v)으로 나뉘어 들어간다.
    # (옛 nn.utils.weight_norm 은 폐기 예정이라 parametrizations 쪽을 쓴다)
    return weight_norm(layer)


class PINN(nn.Module):
    def __init__(self, layers=LAYERS, mean=None, std=None):
        super().__init__()
        # 입력 정규화에 쓰는 평균/표준편차를 buffer 로 두면 가중치와 함께 저장되고 불러와진다.
        self.register_buffer("mean", torch.zeros(layers[0]) if mean is None else mean)
        self.register_buffer("std", torch.ones(layers[0]) if std is None else std)

        modules = []
        for i in range(len(layers) - 2):
            # 2차 미분까지 써야 하므로 ReLU 대신 매끄러운 SiLU(x·sigmoid(x))를 쓴다.
            modules += [_linear(layers[i], layers[i + 1]), nn.SiLU()]
        modules.append(_linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*modules)

    def forward(self, txy):
        return self.net((txy - self.mean) / self.std)


def gradients(output, inputs):
    """∂output/∂inputs. create_graph=True 로 그래프를 남겨야 한 번 더 미분하거나 역전파할 수 있다.

    output 의 각 행은 같은 행의 입력에만 의존하므로, 합을 미분하면 행별 미분이 된다.
    """
    return torch.autograd.grad(output.sum(), inputs, create_graph=True)[0]


def relative_error(pred, target):
    """상대 L2 오차: 예측 오차의 RMS 를 정답의 표준편차로 나눈 값. 1이면 평균만 맞히는 수준."""
    return torch.sqrt(torch.mean((pred - target) ** 2) / torch.var(target, correction=0)).item()


@torch.no_grad()
def field_errors(model, inputs, targets, batch_size=50_000):
    """한 스냅숏에서 c, u, v, p 의 상대 오차와 예측값을 구한다."""
    model.eval()
    device = next(model.parameters()).device
    pred = torch.cat([model(chunk.to(device)).cpu() for chunk in inputs.split(batch_size)])
    errors = {name: relative_error(pred[:, i], targets[:, i]) for i, name in enumerate("cuvp")}
    return errors, pred

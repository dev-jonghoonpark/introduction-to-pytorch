"""5.6 모델 구조와 가중치 확인

집값 예측 MLP를 예로 모델 구조 출력(print), 층별 파라미터 조회(named_parameters),
파라미터 수 세기, state_dict 저장/불러오기를 살펴본다.
교재가 쓰는 외부 패키지 torchsummary 대신 forward hook으로 층별 출력 모양을 직접 뽑는다.

실행: uv run python ch05_mlp/07_model_parameters.py
"""

# %%
import torch
from torch import nn

from ptintro import MODEL_DIR, set_seed

set_seed(42)


# %%
class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(13, 50)
        self.fc2 = nn.Linear(50, 30)
        self.fc3 = nn.Linear(30, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(self.relu(self.fc2(x)))
        return self.fc3(x)


model = Regressor()

# %%
# 1) 모델 구조: __init__에서 등록한 층이 등록 순서대로 나온다(forward의 연산 순서가 아니다).
print("[모델 구조]")
print(model)

# named_children()으로 하위 모듈을 하나씩 꺼낼 수 있다.
print("\n[하위 모듈]")
for name, module in model.named_children():
    print(f"{name:<8} {module}")

# %%
# 2) 파라미터: parameters()는 텐서만, named_parameters()는 이름과 함께 돌려준다.
# Linear(in, out)의 weight는 (out, in), bias는 (out,) 모양이다.
print("\n[파라미터 모양]")
for name, param in model.named_parameters():
    print(f"{name:<12} {tuple(param.shape)!s:<10} requires_grad={param.requires_grad}")

# 층 이름으로 직접 접근해도 된다.
print(f"\nfc1.weight: {tuple(model.fc1.weight.shape)}, fc1.bias: {tuple(model.fc1.bias.shape)}")
print(f"fc3.bias 값: {model.fc3.bias}")  # nn.Parameter는 requires_grad=True인 텐서다

# %%
# 3) 파라미터 수 세기: numel()은 텐서의 원소 개수다.
print("\n[파라미터 수]")
for name, param in model.named_parameters():
    print(f"{name:<12} {param.numel():>6,}")
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"전체 {total:,}개, 학습 대상 {trainable:,}개")
# 검산: (13*50 + 50) + (50*30 + 30) + (30*1 + 1) = 700 + 1530 + 31 = 2261

# 특정 층을 얼리면(requires_grad=False) 학습 대상에서 빠진다. 9장의 모델 프리징에서 쓴다.
model.fc1.requires_grad_(False)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"fc1을 얼린 뒤 학습 대상 {trainable:,}개")
model.fc1.requires_grad_(True)


# %%
# 4) 층별 출력 모양 요약: torchsummary.summary()를 대신하는 간단한 구현.
# forward hook은 층의 forward가 끝날 때마다 (모듈, 입력, 출력)을 받아 호출된다.
def summary(model, input_size):
    rows, hooks = [], []

    def hook(module, inputs, output):
        n_params = sum(p.numel() for p in module.parameters())
        rows.append((type(module).__name__, tuple(output.shape), n_params))

    for module in model.modules():
        if not list(module.children()):  # 하위 모듈이 없는 말단 층에만 건다
            hooks.append(module.register_forward_hook(hook))

    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_size))
    for h in hooks:
        h.remove()  # 다 쓴 hook은 반드시 제거한다

    print(f"{'층':<12}{'출력 모양':<16}{'파라미터 수':>10}")
    for layer, shape, n_params in rows:
        print(f"{layer:<12}{shape!s:<18}{n_params:>12,}")


print("\n[층별 요약] 입력 (10, 13) = 배치 10개, 특징 13개")
summary(model, (10, 13))
# ReLU가 두 번 나오는 것은 같은 모듈을 forward에서 두 번 호출했기 때문이다.

# %%
# 5) state_dict: 파라미터 이름 → 텐서로 이뤄진 순서 있는 사전. 저장과 불러오기의 단위다.
state = model.state_dict()
print("\n[state_dict]")
for key, value in state.items():
    print(f"{key:<12} {tuple(value.shape)}")

# 저장: 모델 객체를 통째로 저장하지 않고 state_dict만 저장한다.
MODEL_DIR.mkdir(parents=True, exist_ok=True)
path = MODEL_DIR / "ch05_regressor.pt"
torch.save(model.state_dict(), path)

# 불러오기: 같은 구조의 모델을 새로 만들고 가중치만 채운다.
# weights_only=True는 텐서 같은 안전한 자료형만 읽어 임의 코드 실행을 막는다.
restored = Regressor()
result = restored.load_state_dict(torch.load(path, weights_only=True))
print(f"\n불러오기 결과: {result}")

x = torch.rand(4, 13)
model.eval()
restored.eval()
with torch.no_grad():
    same = torch.equal(model(x), restored(x))
print(f"원래 모델과 불러온 모델의 출력이 같은가: {same}")

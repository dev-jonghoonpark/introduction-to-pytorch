import torch
from mat_to_numpy import load_data
from utils import LAYERS, PINN

torch.manual_seed(0)

print("1) 층 크기")
print(f"   LAYERS = {LAYERS}")
print(
    f"   → 입력 {LAYERS[0]}개 (t, x, y), 은닉층 {len(LAYERS) - 2}개 × {LAYERS[1]} 노드, 출력 {LAYERS[-1]}개 (c, u, v, p)"
)
print()

print("2) 좌표 5개를 넣으면")
model = PINN()
txy = torch.tensor(
    [[0.24, 3.0, 1.0], [2.00, 3.0, 1.0], [14.88, 3.0, 1.0], [14.88, 5.0, -1.0], [14.88, 1.5, 0.0]]
)
out = model(txy)
print(f"   입력 txy : {tuple(txy.shape)}  ← (점 수, 3)")
print(f"   출력     : {tuple(out.shape)}  ← (점 수, 4)")
print("        t      x      y   →      c        u        v        p")
for a, b in zip(txy.tolist(), out.tolist()):
    print(
        f"   {a[0]:6.2f}  {a[1]:5.2f}  {a[2]:5.2f}   → {b[0]:7.4f}  {b[1]:7.4f}  {b[2]:7.4f}  {b[3]:7.4f}"
    )
print("   → 아직 학습하지 않았으므로 값에는 뜻이 없다. 좌표 하나에 숫자 네 개가 나온다는 것만 본다")
print()

print("3) 파라미터")
n_params = sum(p.numel() for p in model.parameters())
print(f"   학습되는 숫자: {n_params:,}개")
print(
    f"   Linear 층 수 : {sum(isinstance(m, torch.nn.Linear) for m in model.net)}개, SiLU {sum(isinstance(m, torch.nn.SiLU) for m in model.net)}개"
)
for name, p in list(model.named_parameters())[:3]:
    print(f"   {name}: {tuple(p.shape)}")
print(
    "   → 가중치가 original0(행마다 크기 g 하나)과 original1(방향 v)로 나뉘어 있다. weight_norm 이 한 일이다"
)
first = model.net[0]
g, v = first.parametrizations.weight.original0, first.parametrizations.weight.original1
rebuilt = g * v / v.norm(dim=1, keepdim=True)
print(f"   g · v/‖v‖ 가 실제 weight 와 같은가: {torch.allclose(rebuilt, first.weight)}")
print()

print("4) 입력 정규화: 평균과 표준편차를 모델 안에 넣어 둔다")
txy_data, c_data, txy_eqns, fields = load_data()
mean, std = txy_data.mean(dim=0), txy_data.std(dim=0)
print(f"   학습 좌표의 평균    (t, x, y) = {[round(v, 3) for v in mean.tolist()]}")
print(f"   학습 좌표의 표준편차 (t, x, y) = {[round(v, 3) for v in std.tolist()]}")
model = PINN(mean=mean, std=std)
z = (txy_data[:100_000] - model.mean) / model.std
print(
    f"   정규화 전 좌표 범위: t {txy_data[:, 0].min().item():.2f}~{txy_data[:, 0].max().item():.2f}, x {txy_data[:, 1].min().item():.2f}~{txy_data[:, 1].max().item():.2f}, y {txy_data[:, 2].min().item():.2f}~{txy_data[:, 2].max().item():.2f}"
)
print(
    f"   정규화 후 (첫 층에 들어가는 값): 평균 {[round(v, 2) for v in z.mean(dim=0).tolist()]}, 표준편차 {[round(v, 2) for v in z.std(dim=0).tolist()]}"
)
print()

print("5) mean, std 는 buffer 다: 학습되지 않지만 state_dict 에 들어간다")
print(f"   parameters() 에 있는가: {any(p is model.mean for p in model.parameters())}")
print(f"   state_dict 에 있는가  : {'mean' in model.state_dict() and 'std' in model.state_dict()}")
print(
    f"   state_dict 항목 {len(model.state_dict())}개 = buffer 2개 + Linear {len(LAYERS) - 1}개 × (bias, g, v) 3개"
)
other = PINN()
print(f"   새로 만든 PINN() 의 mean: {other.mean.tolist()}  ← 기본값")
other.load_state_dict(model.state_dict())
print(
    f"   load_state_dict 뒤의 mean: {[round(v, 3) for v in other.mean.tolist()]}  ← 가중치와 함께 따라온다"
)

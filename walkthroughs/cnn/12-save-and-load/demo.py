import torch
from resnet import MODEL_PATH, build_model, load_model, make_loaders, save_model
from torch import nn

from ptintro import ROOT

torch.manual_seed(0)
torch.set_num_threads(1)
device = torch.device("cpu")

trainloader, _ = make_loaders()
images = torch.stack([trainloader.dataset[i][0] for i in range(64)])
labels = torch.tensor([trainloader.dataset[i][1] for i in range(64)])

print("※ 저장할 것이 있도록 resnet18을 사진 64장으로 5번만 갱신해 둔다 (11단계의 5)와 같다)")
model = build_model("resnet18").to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()
for _ in range(5):
    optimizer.zero_grad()
    nn.functional.cross_entropy(model(images), labels).backward()
    optimizer.step()
print()

print("1) 무엇이 저장되나: model.state_dict()")
state = model.state_dict()
params = dict(model.named_parameters())
buffers = [k for k in state if k not in params]
print(f"   항목 {len(state)}개 = 파라미터 {len(params)}개 + 버퍼 {len(buffers)}개")
print("   앞의 7개:")
for key in list(state)[:7]:
    kind = "파라미터" if key in params else "버퍼"
    print(f"     {key:<42} {tuple(state[key].shape)!s:<16} {kind}")
print(
    "   → 버퍼는 기울기로 배우지 않지만 모델의 일부인 값이다. 배치 정규화가 학습 중에 적어 둔 평균과 분산이 여기 있다"
)
print("   → 7단계에서 본 대로 eval 모드는 이 기록을 쓴다. 파라미터만 저장하면 평가 결과가 달라진다")
print()

print("2) 저장: save_model(model)")
save_model(model)
print(f"   {MODEL_PATH.relative_to(ROOT)}  {MODEL_PATH.stat().st_size / 1024 / 1024:.1f} MB")
n_values = sum(v.numel() for v in state.values())
print(f"   숫자 {n_values:,}개 × 4바이트(float32) ≈ {n_values * 4 / 1024 / 1024:.1f} MB")
print()

print('3) 불러오기: load_model("resnet18", device)')
loaded = load_model("resnet18", device)
print(f"   새로 만든 모델인가: {loaded is not model}")
model.eval()
loaded.eval()
with torch.no_grad():
    a, b = model(images), loaded(images)
    fresh = build_model("resnet18").eval()(images)
print(
    f"   같은 사진 64장에 대한 점수의 차이 (저장한 모델 vs 불러온 모델): {(a - b).abs().max():.6f}"
)
print(
    f"   비교: 가중치를 채우지 않은 새 모델과의 차이                   : {(a - fresh).abs().max():.6f}"
)
print("   → 파일에는 숫자만 들어 있다. 같은 구조의 모델을 먼저 만들고 거기에 숫자를 채운다")
print()

print("4) 구조가 다르면 채울 수 없다")
try:
    load_model("resnet34", device)
except RuntimeError as error:
    lines = str(error).splitlines()
    print('   load_model("resnet34", device) → RuntimeError:')
    print(f"     {lines[0]}")
    print(f"     {lines[1].strip()[:110]} ...")
print("   → resnet34에는 resnet18에 없는 블록이 있다. 그 블록에 채울 숫자가 파일에 없다")
try:
    build_model("resnet18", width=64).load_state_dict(torch.load(MODEL_PATH, weights_only=True))
except RuntimeError as error:
    mismatch = [line for line in str(error).splitlines() if "size mismatch" in line]
    print("   width가 다른 모델에 채워도 오류: " + mismatch[0].strip()[:118] + " ...")
print("   → 저장할 때의 이름과 WIDTH를 그대로 써야 한다. load_model이 이름을 인자로 받는 이유다")

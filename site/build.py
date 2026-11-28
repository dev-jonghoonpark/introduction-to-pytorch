"""walkthroughs/ → docs/ (GitHub Pages)

    uv run python site/build.py

큰 예제를 "빈 파일에서 시작해 한 조각씩 더해 가는" 단계별 튜토리얼로 보여 주는 정적 사이트를 만든다.
시리즈 하나는 walkthroughs/<시리즈>/ 이고, 그 안의 NN-이름/ 폴더가 단계 하나다.

    walkthroughs/<시리즈>/series.toml      제목, 소개, 완성본이 되는 예제 스크립트
    walkthroughs/<시리즈>/NN-이름/README.md   설명 (첫 줄 '# 제목', 첫 '> ' 줄이 한 줄 요약)
    walkthroughs/<시리즈>/NN-이름/*.py        그 단계까지의 코드 (demo.py 제외, 여러 파일 가능)
    walkthroughs/<시리즈>/NN-이름/demo.py     그 단계 코드를 실제로 돌려 보는 코드
    walkthroughs/<시리즈>/NN-이름/output.txt  demo.py 출력 (tools/run_step.py 가 만든다)
    walkthroughs/<시리즈>/NN-이름/images/     demo.py 가 저장한 그림. output.txt 의 [[image:이름]] 자리에 들어간다

이 스크립트는 실행은 하지 않는다. 결과를 다시 만들려면 `uv run python tools/run_step.py <시리즈> all`.
"""

import difflib
import html
import re
import shutil
import sys
import tomllib
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.token import Token

ROOT = Path(__file__).resolve().parents[1]
WALK_DIR = ROOT / "walkthroughs"
OUT = ROOT / "docs"
REPO = "https://github.com/dev-jonghoonpark/introduction-to-pytorch"
BRANCH = "master"
SITE_TITLE = "파이토치 예제 한 단계씩"
BLOG = "https://dev-jonghoonpark.github.io/"

# ── 코드 하이라이트 (줄 단위) ─────────────────────────────────────────────────

_fmt = HtmlFormatter()


def _css_class(ttype):
    while ttype not in _fmt.ttype2class and ttype is not Token:
        ttype = ttype.parent
    return _fmt.ttype2class.get(ttype, "")


def highlight_lines(code):
    """여러 줄 문자열(docstring 등)이 있어도 줄마다 닫힌 HTML이 되도록 토큰을 줄 단위로 자른다."""
    lines = [[]]
    for ttype, value in PythonLexer().get_tokens(code):
        cls = _css_class(ttype)
        for i, part in enumerate(value.split("\n")):
            if i:
                lines.append([])
            if part:
                esc = html.escape(part)
                lines[-1].append(f'<span class="{cls}">{esc}</span>' if cls else esc)
    out = ["".join(l) for l in lines]
    n = code.count("\n") + (0 if code.endswith("\n") else 1)
    return (out + [""] * n)[:n]


# ── diff ─────────────────────────────────────────────────────────────────────

CONTEXT = 3


def row(kind, old_no, new_no, code_html):
    sign = {"add": "+", "del": "−", "ctx": ""}[kind]
    return (
        f'<tr class="{kind}"><td class="ln">{old_no or ""}</td><td class="ln">{new_no or ""}</td>'
        f'<td class="sg">{sign}</td><td class="cd">{code_html or " "}</td></tr>'
    )


def render_diff(old, new):
    a, b = old.splitlines(), new.splitlines()
    ha, hb = highlight_lines(old) if old else [], highlight_lines(new)
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    rows, added, removed = [], set(), 0
    for idx, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            n = i2 - i1
            head = CONTEXT if idx > 0 else 0
            tail = CONTEXT if idx < len(ops) - 1 else 0
            if n <= head + tail + 2:
                rows += [row("ctx", i1 + k + 1, j1 + k + 1, hb[j1 + k]) for k in range(n)]
                continue
            rows += [row("ctx", i1 + k + 1, j1 + k + 1, hb[j1 + k]) for k in range(head)]
            hidden = [row("ctx", i1 + k + 1, j1 + k + 1, hb[j1 + k]) for k in range(head, n - tail)]
            # tbody는 중첩할 수 없으므로 현재 tbody를 닫고 접힘 버튼·숨긴 줄을 별도 tbody로 둔다
            rows.append(
                f'</tbody><tbody class="fold"><tr><td colspan="4"><button type="button">⋯ 그대로인 {len(hidden)}줄 펼치기</button></td></tr></tbody>'
                f'<tbody class="hidden">{"".join(hidden)}</tbody><tbody>'
            )
            rows += [row("ctx", i1 + k + 1, j1 + k + 1, hb[j1 + k]) for k in range(n - tail, n)]
        else:
            for k in range(i1, i2):
                rows.append(row("del", k + 1, None, ha[k]))
                removed += 1
            for k in range(j1, j2):
                rows.append(row("add", None, k + 1, hb[k]))
                added.add(k)
    diff_html = f'<table class="code diff"><tbody>{"".join(rows)}</tbody></table>'
    full_rows = "".join(
        f'<tr class="{"add" if k in added else "ctx"}"><td class="ln">{k + 1}</td><td class="cd">{hb[k] or " "}</td></tr>'
        for k in range(len(b))
    )
    full_html = f'<table class="code full"><tbody>{full_rows}</tbody></table>'
    return diff_html, full_html, len(added), removed, len(b)


def render_plain_code(code):
    rows = "".join(
        f'<tr class="ctx"><td class="ln">{k + 1}</td><td class="cd">{h or " "}</td></tr>'
        for k, h in enumerate(highlight_lines(code))
    )
    return f'<table class="code full"><tbody>{rows}</tbody></table>'


# ── 마크다운 (수식 보호) ─────────────────────────────────────────────────────


def render_md(text):
    stash = []

    def keep(m):
        stash.append(html.escape(m.group(0)))
        return f"\x00{len(stash) - 1}\x00"

    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", keep, text, flags=re.DOTALL)
    out = markdown.markdown(text, extensions=["tables", "fenced_code"])
    out = re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], out)
    out = out.replace('<a href="http', '<a target="_blank" rel="noopener" href="http')
    return out


# ── 실행 결과 ────────────────────────────────────────────────────────────────


def render_output(step, text):
    parts = re.split(r"\[\[image:([\w-]+)\]\]\n?", text)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 0:
            p = p.strip("\n")
            if p:
                out.append(f'<pre class="out">{html.escape(p)}</pre>')
        else:
            out.append(
                f'<figure class="shot"><img src="images/{step["slug"]}/{p}.png" alt="{p}" loading="lazy"></figure>'
            )
    return "\n".join(out)


# ── 페이지 틀 ────────────────────────────────────────────────────────────────

HEAD = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css">
<link rel="stylesheet" href="{root}style.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/contrib/auto-render.min.js"></script>
<script defer src="{root}app.js"></script>
</head>
<body>
"""


def foot(series=None):
    src = f"{REPO}/tree/{BRANCH}/walkthroughs/{series['name']}" if series else REPO
    return (
        f'<footer class="foot">교재: 「딥러닝을 위한 파이토치 입문」 예제를 현재 PyTorch에 맞춰 다시 쓴 코드 · '
        f'소스: <a href="{src}" target="_blank" rel="noopener">introduction-to-pytorch</a></footer>'
    )


def sidebar(series, current=None):
    steps = series["steps"]
    lis = "".join(
        f'<li><a href="{s["slug"]}.html"{' aria-current="page"' if current and s["num"] == current["num"] else ""}>'
        f'<span class="num">{s["num"]:02d}</span><span>{html.escape(s["title"])}</span></a></li>'
        for s in steps
    )
    label = (
        f"{current['num']:02d} / {len(steps)} · {html.escape(current['title'])}"
        if current
        else "단계 목록"
    )
    return f"""<nav class="side">
  <a class="brand" href="index.html">{html.escape(series["kicker"])}<br><b>{html.escape(series["title"])}</b></a>
  <details class="toc" open><summary>{label}</summary><ol>{lis}</ol>
  <div class="part"><a href="../index.html">← 다른 예제 보기</a></div></details>
</nav>"""


def code_block(series, s, prev):
    """단계의 코드 파일마다 이전 단계와의 diff, 파일 전체를 탭으로 보여 준다."""
    blocks = []
    for name, code in s["files"].items():
        old = prev["files"].get(name, "") if prev else ""
        diff_html, full_html, n_add, n_del, n_lines = render_diff(old, code)
        if prev and n_add == 0 and n_del == 0:
            continue  # 이번 단계에서 바뀌지 않은 파일
        stat = f'<span class="plus">+{n_add}</span> <span class="minus">−{n_del}</span> · 파일 전체 {n_lines}줄'
        new = "" if old or not prev else " <small>(새 파일)</small>"
        url = f"{REPO}/blob/{BRANCH}/walkthroughs/{series['name']}/{s['slug']}/{name}"
        blocks.append(f"""<section class="block">
  <div class="block-head">
    <h2>코드 변화 · <code>{name}</code>{new}</h2>
    <div class="stat">{stat}</div>
  </div>
  <p class="hint">이전 단계의 <code>{name}</code>와 비교했다. 초록 줄이 새로 생긴 줄, 빨간 줄이 사라진 줄이다.</p>
  <div class="tabs" role="tablist">
    <button role="tab" aria-selected="true" data-tab="diff">바뀐 부분</button>
    <button role="tab" aria-selected="false" data-tab="full">파일 전체</button>
    <a class="src" href="{url}" target="_blank" rel="noopener">GitHub에서 보기 ↗</a>
  </div>
  <div class="tabpanel" data-panel="diff">{diff_html}</div>
  <div class="tabpanel" data-panel="full" hidden>{full_html}</div>
</section>""")
    return "\n".join(blocks)


def step_page(series, i):
    steps = series["steps"]
    s = steps[i]
    prev = steps[i - 1] if i > 0 else None
    nxt = steps[i + 1] if i + 1 < len(steps) else None
    nav = '<nav class="pager">'
    nav += (
        f'<a class="prev" href="{prev["slug"]}.html"><small>← 이전 {prev["num"]:02d}</small>{html.escape(prev["title"])}</a>'
        if prev
        else '<a class="prev" href="index.html"><small>← 처음으로</small>소개</a>'
    )
    nav += (
        f'<a class="next" href="{nxt["slug"]}.html"><small>다음 {nxt["num"]:02d} →</small>{html.escape(nxt["title"])}</a>'
        if nxt
        else '<a class="next" href="index.html"><small>끝 →</small>처음으로</a>'
    )
    nav += "</nav>"
    notes = ""
    if s["notes_html"]:
        notes = f'<section class="block notes"><div class="block-head"><h2>참고</h2></div><div class="prose">{s["notes_html"]}</div></section>'
    progress = s["num"] / len(steps) * 100
    return (
        HEAD.format(
            title=f"{s['num']:02d}. {html.escape(s['title'])} · {html.escape(series['title'])}",
            desc=html.escape(s["summary"]),
            root="../",
        )
        + f"""<div class="progress"><span style="width:{progress:.1f}%"></span></div>
<div class="layout">
{sidebar(series, s)}
<main data-prev="{prev["slug"] + ".html" if prev else "index.html"}" data-next="{nxt["slug"] + ".html" if nxt else "index.html"}">
<header class="step-head">
  <div class="kicker">STEP {s["num"]:02d} <span>/ {len(steps)}</span></div>
  <h1>{html.escape(s["title"])}</h1>
</header>
<article class="prose">{s["body_html"]}</article>

{code_block(series, s, prev)}

<section class="block">
  <div class="block-head"><h2>실행 결과</h2></div>
  <details class="demo"><summary>실행한 코드 <code>demo.py</code> 보기</summary>{render_plain_code(s["demo"])}</details>
  <div class="outputs">{render_output(s, s["output"])}</div>
</section>
{notes}
{nav}
{foot(series)}
</main>
</div>
</body>
</html>
"""
    )


def n_lines(s):
    return sum(code.count("\n") for code in s["files"].values())


def series_index(series):
    steps = series["steps"]
    max_lines = max(n_lines(s) for s in steps) or 1
    bars = "".join(
        f'<a class="bar" href="{s["slug"]}.html" style="--h:{n_lines(s) / max_lines * 100:.1f}%" '
        f'title="{s["num"]:02d}. {html.escape(s["title"])} — {n_lines(s)}줄">'
        f'<span class="fill"></span><span class="lbl">{s["num"]}</span></a>'
        for s in steps
    )
    cards = "".join(
        f'<li><a href="{s["slug"]}.html"><span class="num">{s["num"]:02d}</span>'
        f'<span class="t">{html.escape(s["title"])}</span><span class="d">{html.escape(s["summary"])}</span>'
        f'<span class="lines">{n_lines(s)}줄</span></a></li>'
        for s in steps
    )
    finals = " · ".join(
        f'<a href="{REPO}/blob/{BRANCH}/{path}" target="_blank" rel="noopener"><code>{path}</code></a>'
        for path in series["final"].values()
    )
    first = steps[0]
    return (
        HEAD.format(
            title=f"{html.escape(series['title'])} · {SITE_TITLE}",
            desc=html.escape(series["lede_text"]),
            root="../",
        )
        + f"""<div class="layout">
{sidebar(series)}
<main data-next="{first["slug"]}.html">
<header class="hero">
  <div class="kicker">{html.escape(series["kicker"])}</div>
  <h1>{series["headline"]}</h1>
  <div class="lede">{render_md(series["lede"])}</div>
  <div class="cta"><a class="btn" href="{first["slug"]}.html">01단계부터 시작 →</a><span class="kbd-hint">페이지에서 <kbd>←</kbd> <kbd>→</kbd>로 넘길 수 있다</span></div>
</header>

<section class="growth">
  <h2>단계별 코드 줄 수</h2>
  <div class="bars">{bars}</div>
  <p class="hint">막대를 누르면 그 단계로 간다.</p>
</section>

<section class="howto prose">
  <h2>읽는 법</h2>
  <ul>
    <li><b>코드를 직접 칠 필요는 없다.</b> 단계마다 이전 단계와의 diff가 있고, 탭을 바꾸면 그 시점의 파일 전체를 볼 수 있다.</li>
    <li><b>실행 결과는 진짜다.</b> 각 단계의 <code>demo.py</code>를 그 단계의 코드로 실행한 출력이다. CPU에서 1분 안에 끝나도록 데이터와 반복 횟수를 줄인 단계가 많고, 줄였을 때는 출력에 그렇게 적었다. 오래 걸리는 전체 학습은 미리 돌려 둔 결과를 보여 준다.</li>
    <li><b>마지막 단계의 코드가 완성본이다.</b> 저장소의 {finals}와 같다.</li>
  </ul>
</section>

<section class="part-block"><h2>단계</h2><ol class="cards">{cards}</ol></section>

{foot(series)}
</main>
</div>
</body>
</html>
"""
    )


def site_index(all_series):
    cards = "".join(
        f'<li><a href="{s["name"]}/index.html"><span class="num">{i + 1:02d}</span>'
        f'<span class="t">{html.escape(s["title"])}</span><span class="d">{html.escape(s["lede_text"])}</span>'
        f'<span class="lines">{len(s["steps"])}단계</span></a></li>'
        for i, s in enumerate(all_series)
    )
    return (
        HEAD.format(
            title=SITE_TITLE,
            desc="큰 파이토치 예제를 빈 파일에서 시작해 한 조각씩 쌓아 가며 읽는 튜토리얼",
            root="",
        )
        + f"""<div class="layout">
<nav class="side"><a class="brand" href="index.html">딥러닝을 위한 파이토치 입문<br><b>{SITE_TITLE}</b></a></nav>
<main>
<header class="hero">
  <div class="kicker">INTRODUCTION TO PYTORCH · STEP BY STEP</div>
  <h1>빈 파일에서 완성본까지,<br>예제 코드가 자라는 과정</h1>
  <p class="lede">「딥러닝을 위한 파이토치 입문」의 예제 가운데 규모가 큰 것은 완성된 코드를 한 번에 읽기 어렵다. 여기서는 순서를 거꾸로 한다. <b>가장 단순한 형태</b>에서 시작해 한 번에 한 가지씩 더하고, 단계마다 <b>바뀐 코드</b>와 <b>그 코드를 실제로 돌린 결과</b>를 나란히 보여 준다. 마지막 단계의 코드는 <a href="{REPO}" target="_blank" rel="noopener">저장소</a>의 예제 스크립트와 같다.</p>
</header>
<section class="part-block"><h2>예제</h2><ol class="cards">{cards}</ol></section>
{foot()}
</main>
</div>
</body>
</html>
"""
    )


# ── 읽기 ─────────────────────────────────────────────────────────────────────


def load_series(d):
    meta = tomllib.loads((d / "series.toml").read_text())
    steps = []
    for sd in sorted(p for p in d.iterdir() if p.is_dir() and re.match(r"\d\d-", p.name)):
        readme = (sd / "README.md").read_text()
        title, body = readme.split("\n", 1)
        m = re.search(r"^> (.+)$", body, flags=re.MULTILINE)
        summary = m.group(1).strip() if m else ""
        if m:
            body = body[: m.start()] + body[m.end() :]
        body, _, notes = body.partition("\n## 참고\n")
        steps.append(
            {
                "dir": sd,
                "slug": sd.name,
                "num": int(sd.name[:2]),
                "title": title.lstrip("# ").strip(),
                "summary": re.sub(r"[`*]", "", summary),
                "body_html": render_md(body),
                "notes_html": render_md(notes) if notes.strip() else "",
                "files": {
                    p.name: p.read_text() for p in sorted(sd.glob("*.py")) if p.name != "demo.py"
                },
                "demo": (sd / "demo.py").read_text(),
                "output": (sd / "output.txt").read_text()
                if (sd / "output.txt").exists()
                else "(아직 실행하지 않음)",
                "images": sorted((sd / "images").glob("*.png")) if (sd / "images").exists() else [],
            }
        )
    lede = meta["lede"].strip()
    return {
        "name": d.name,
        "order": meta.get("order", 99),
        "title": meta["title"],
        "kicker": meta["kicker"],
        "headline": meta["headline"],
        "lede": lede,
        "lede_text": re.sub(r"[`*]|\[([^\]]+)\]\([^)]+\)", r"\1", lede.split("\n")[0]),
        "final": meta.get("final", {}),
        "steps": steps,
    }


def check_final(series):
    """마지막 단계의 코드가 저장소의 예제 스크립트와 같은지 확인한다."""
    problems = []
    last = series["steps"][-1]
    for name, path in series["final"].items():
        target = ROOT / path
        if name not in last["files"]:
            problems.append(f"{series['name']}: 마지막 단계에 {name} 이 없다")
        elif not target.exists():
            problems.append(f"{series['name']}: {path} 가 없다")
        elif last["files"][name] != target.read_text():
            problems.append(f"{series['name']}: 마지막 단계의 {name} 이 {path} 와 다르다")
    return problems


def build():
    all_series = sorted(
        (load_series(d) for d in WALK_DIR.iterdir() if (d / "series.toml").exists()),
        key=lambda s: (s["order"], s["name"]),
    )
    all_series = [s for s in all_series if s["steps"]]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for name in ("style.css", "app.js"):
        shutil.copy(ROOT / "site" / name, OUT / name)
    problems = []
    for series in all_series:
        out = OUT / series["name"]
        out.mkdir()
        (out / "index.html").write_text(series_index(series))
        for i, s in enumerate(series["steps"]):
            (out / f"{s['slug']}.html").write_text(step_page(series, i))
            for img in s["images"]:
                dst = out / "images" / s["slug"] / img.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(img, dst)
        problems += check_final(series)
        print(f"docs/{series['name']}/: index + {len(series['steps'])} steps")
    (OUT / "index.html").write_text(site_index(all_series))
    (OUT / ".nojekyll").write_text("")
    if problems:
        sys.exit("완성본 불일치:\n  " + "\n  ".join(problems))


if __name__ == "__main__":
    build()

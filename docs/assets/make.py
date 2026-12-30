"""The pictures of the READMEs: python docs/assets/make.py

banner-*.svg   the name, and two cards of different size: 40 layers on the main card, the first 10 of a long prompt on the second
speed-*.svg    rllm against vLLM, the six cases of the table in the README, one file for each language

Each comes for a light and a dark page. No fonts or scripts are loaded. After a new measurement change CASES here and the tables.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "system-ui, -apple-system, 'Segoe UI', 'Noto Sans', 'Noto Sans CJK SC', 'Noto Sans CJK JP', sans-serif"
MODES = {
    "light": dict(ink="#191919", soft="#666666", grid="#e7e7e7", base="#c2c2c2", more="#257de0", less="#ec4647", main="#257de0", second="#f47230", card="#f6f8fa", edge="#c2c2c2"),
    "dark": dict(ink="#efefef", soft="#9c9c9c", grid="#303030", base="#5a5a5a", more="#338ced", less="#eb6263", main="#338ced", second="#e76624", card="#161b22", edge="#474747"),
}
# rllm / vLLM of 27 December 2026, above 1 where rllm is faster: docs/en/performance.md.
CASES = [("story", 1.46), ("read", 1.34), ("code", 1.22), ("done", 1.09), ("long", 0.89), ("agents", 0.85)]
WORDS = {
    "en": dict(
        title="Speed of rllm relative to vLLM", slower="rllm slower", faster="rllm faster", same="1.0 = same speed", point=".",
        story=("Writing a story", "one session"), read=("Reading a prompt of 88K tokens", "one session"), code=("Writing code", "one session"),
        done=("Four 86K prompts, until all are done", "total time"), long=("Four 86K prompts, slowest session", "writing speed"),
        agents=("Four coding agents, slowest session", "writing speed, 16K prompts")),
    "vi": dict(
        title="Tốc độ của rllm so với vLLM", slower="rllm chậm hơn", faster="rllm nhanh hơn", same="1,0 = ngang nhau", point=",",
        story=("Viết truyện", "một phiên"), read=("Đọc prompt 88K token", "một phiên"), code=("Viết mã", "một phiên"),
        done=("Bốn prompt 86K, đến khi xong tất cả", "tổng thời gian"), long=("Bốn prompt 86K, phiên chậm nhất", "tốc độ sinh"),
        agents=("Bốn coding agent, phiên chậm nhất", "tốc độ sinh, prompt 16K")),
    "zh-CN": dict(
        title="rllm 相对于 vLLM 的速度", slower="rllm 更慢", faster="rllm 更快", same="1.0 = 速度相同", point=".",
        story=("编写故事", "单会话"), read=("读取 88K token 的提示词", "单会话"), code=("编写代码", "单会话"),
        done=("4 个 86K 提示词，全部完成", "总耗时"), long=("4 个 86K 提示词，最慢会话", "生成速度"),
        agents=("4 个编程 Agent，最慢会话", "生成速度，16K 提示词")),
    "ja": dict(
        title="vLLM に対する rllm の速度", slower="rllm が遅い", faster="rllm が速い", same="1.0 = 同じ速度", point=".",
        story=("物語の生成", "1 セッション"), read=("88K トークンのプロンプト読み込み", "1 セッション"), code=("コード生成", "1 セッション"),
        done=("86K プロンプト 4 件、全完了まで", "合計時間"), long=("86K プロンプト 4 件、最遅セッション", "生成速度"),
        agents=("コーディングエージェント 4 件、最遅", "生成速度、16K プロンプト")),
}


def speed(words, c):
    left, right, top, row = 330, 800, 44, 46
    low, high = 0.8, 1.5
    height = top + row * len(CASES) + 34

    def x(v):
        return round(left + (v - low) / (high - low) * (right - left), 1)

    def number(v, digits):
        return f"{v:.{digits}f}".replace(".", words["point"])

    told = "; ".join(f"{words[k][0]}: {number(v, 2)}×" for k, v in CASES)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" width="860" height="{height}" role="img" font-family="{FONT}">',
           f"<title>{words['title']}</title><desc>{told}</desc>"]
    bottom = top + row * len(CASES)
    for v in (0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5):
        out.append(f'<path d="M{x(v)} {top}V{bottom}" stroke="{c["grid"]}"/>')
    for v in (0.8, 1.0, 1.2, 1.4):
        out.append(f'<text x="{x(v)}" y="{bottom + 20}" font-size="12" text-anchor="middle" fill="{c["soft"]}">{number(v, 1)}×</text>')
    out.append(f'<text x="{x(1) - 12}" y="26" font-size="13" text-anchor="end" fill="{c["soft"]}">← {words["slower"]}</text>')
    out.append(f'<text x="{x(1) + 12}" y="26" font-size="13" fill="{c["soft"]}">{words["faster"]} →</text>')
    out.append(f'<text x="{right}" y="26" font-size="12" text-anchor="end" fill="{c["soft"]}">{words["same"]}</text>')
    for i, (key, v) in enumerate(CASES):
        y = top + row * i + row / 2
        name, under = words[key]
        out.append(f'<text x="{left - 22}" y="{y - 2}" font-size="14" text-anchor="end" fill="{c["ink"]}">{name}</text>')
        out.append(f'<text x="{left - 22}" y="{y + 14}" font-size="12" text-anchor="end" fill="{c["soft"]}">{under}</text>')
        a, b, r, h = x(1), x(v), 4, 20
        s = 1 if v > 1 else -1
        out.append(f'<path d="M{a} {y - h / 2}H{b - s * r}Q{b} {y - h / 2} {b} {y - h / 2 + r}V{y + h / 2 - r}Q{b} {y + h / 2} {b - s * r} {y + h / 2}H{a}Z" fill="{c["more" if v > 1 else "less"]}"/>')
        # On the side of the bar, also to the left: there it would run into the names otherwise.
        at, anchor = (b + 8, "start") if v > 1 else (a + 8, "start")
        out.append(f'<text x="{at}" y="{y + 5}" font-size="14" font-weight="600" text-anchor="{anchor}" fill="{c["ink"]}">{number(v, 2)}×</text>')
    out.append(f'<path d="M{x(1)} {top - 6}V{bottom}" stroke="{c["base"]}" stroke-width="1.5"/>')
    return "\n".join(out + ["</svg>", ""])


def banner(c):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 220" width="860" height="220" role="img">', "<title>rllm</title>", "<style>",
           "@keyframes go{0%,100%{opacity:.42}12%{opacity:1}45%{opacity:.42}}", ".l{opacity:.42;animation:go 4s ease-in-out infinite}",
           "@media (prefers-reduced-motion:reduce){.l{animation:none;opacity:.85}}", "</style>"]
    # The letters are drawn, for no font is the same everywhere.
    out.append(f'<g fill="none" stroke="{c["ink"]}" stroke-width="17" stroke-linecap="round" stroke-linejoin="round">'
               '<path d="M48 148V92M48 114C48 98 60 90 78 92"/><path d="M108 58V148"/><path d="M142 58V148"/>'
               '<path d="M176 148V92M176 114C176 98 186 91 198 91C212 91 220 100 220 114V148M220 114C220 98 230 91 242 91C256 91 264 100 264 114V148"/></g>')

    def card(x, y, w, h, gb):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{c["card"]}" stroke="{c["edge"]}" stroke-width="1.5"/>')
        out.append(f'<text x="{x + 16}" y="{y + 25}" font-size="13" font-family="{FONT}" fill="{c["soft"]}">{gb}</text>')

    # Main card: 40 layers in one row. Second card: the first ten, which it reads ahead.
    card(424, 22, 412, 104, "48 GB")
    for i in range(40):
        out.append(f'<rect class="l" x="{440 + i * 9.6:.1f}" y="60" width="6" height="50" rx="2" fill="{c["main"]}" style="animation-delay:{1 + i * 0.05:.2f}s"/>')
    card(424, 146, 128, 60, "16 GB")
    for i in range(10):
        out.append(f'<rect class="l" x="{440 + i * 9.6:.1f}" y="178" width="6" height="18" rx="2" fill="{c["second"]}" style="animation-delay:{i * 0.08:.2f}s"/>')
    out.append(f'<path d="M552 176H566Q576 176 576 166V132M570 139L576 131L582 139" fill="none" stroke="{c["second"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    return "\n".join(out + ["</svg>", ""])


def main():
    for mode, c in MODES.items():
        (HERE / f"banner-{mode}.svg").write_text(banner(c), encoding="utf-8", newline="\n")
        for lang, words in WORDS.items():
            (HERE / f"speed-{lang}-{mode}.svg").write_text(speed(words, c), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

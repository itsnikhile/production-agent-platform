"""Generate the animated README GIFs. Run: python scripts/make_readme_gifs.py"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
W, H = 880, 420
BG = (13, 17, 23)
PANEL = (22, 27, 34)
ACCENT = (88, 166, 255)
GREEN = (63, 185, 80)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)


def font(size, bold=False):
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def frame(title, boxes, active, footer):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.text((36, 26), title, font=font(30, bold=True), fill=TEXT)
    box_w, box_h, gap, y = 152, 150, 14, 110
    total = len(boxes) * box_w + (len(boxes) - 1) * gap
    x = (W - total) // 2
    for i, (head, lines) in enumerate(boxes):
        outline = ACCENT if i == active else (48, 54, 61)
        fill = (28, 38, 54) if i == active else PANEL
        draw.rounded_rectangle([x, y, x + box_w, y + box_h], 14,
                               fill=fill, outline=outline, width=3)
        draw.text((x + 12, y + 16), head, font=font(19, bold=True),
                  fill=ACCENT if i == active else TEXT)
        ly = y + 56
        for line in lines:
            draw.text((x + 12, ly), line, font=font(15), fill=MUTED)
            ly += 26
        if i < len(boxes) - 1:
            ax = x + box_w + 2
            draw.line([ax, y + box_h // 2, ax + gap - 4, y + box_h // 2],
                      fill=ACCENT, width=3)
            draw.polygon([(ax + gap - 4, y + box_h // 2 - 6),
                          (ax + gap - 4, y + box_h // 2 + 6),
                          (ax + gap + 2, y + box_h // 2)], fill=ACCENT)
        x += box_w + gap
    draw.text((36, H - 52), footer, font=font(18), fill=GREEN)
    return img


def save_gif(name, title, boxes, footer):
    frames = [frame(title, boxes, i, footer) for i in range(len(boxes))]
    frames.append(frames[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT / name, save_all=True, append_images=frames[1:],
                   duration=[900] * (len(frames) - 1) + [1600], loop=0)
    print(f"wrote {OUT / name}")


if __name__ == "__main__":
    save_gif(
        "how-it-works.gif",
        "Production Agent Platform",
        [
            ("Guardrail", ["injection check", "on input and", "retrieved text"]),
            ("Plan", ["LangGraph node", "picks doc, SQL,", "or write path"]),
            ("Tools", ["hybrid search", "read only SQL", "via MCP too"]),
            ("Approval", ["human interrupt", "before any", "write action"]),
            ("Answer", ["citations", "PII redacted", "trace + cost"]),
        ],
        "Runs offline. No API key needed for the demo.",
    )
    save_gif(
        "eval-gate.gif",
        "Eval Gate in CI",
        [
            ("Golden set", ["36 questions", "docs, SQL,", "refusals"]),
            ("Run agent", ["fresh thread", "per question", "no cache"]),
            ("Checks", ["source hit", "keyword judge", "guardrails"]),
            ("Scores", ["35 of 36 pass", "source 96.4%", "refusal 100%"]),
            ("Gate", ["CI fails below", "thresholds", "exit nonzero"]),
        ],
        "Every number from a real seeded run.",
    )

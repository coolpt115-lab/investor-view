# 홈 화면 아이콘(PNG) 만들기:  python scripts/make_icons.py  →  icons/icon-180.png, icon-192.png, icon-512.png
# 페이지와 같은 짙은 남색 바탕 위에 파란 말풍선(의견)과 그 안의 오르는 선(시장).
# 아이폰이 모서리를 둥글게 깎으므로 바탕은 꽉 채웁니다.
from pathlib import Path
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent.parent / 'icons'
out.mkdir(exist_ok=True)

S = 1024
img = Image.new('RGB', (S, S), (0x09, 0x0d, 0x16))
d = ImageDraw.Draw(img)

blue, light = (0x3b, 0x82, 0xf6), (0x93, 0xc5, 0xfd)
# 말풍선 몸통과 꼬리
x0, y0, x1, y1 = S * .16, S * .18, S * .84, S * .70
d.rounded_rectangle([x0, y0, x1, y1], radius=S * .10, fill=blue)
d.polygon([(S * .28, y1 - 4), (S * .44, y1 - 4), (S * .24, S * .86)], fill=blue)
# 안쪽 오르는 꺾은선 + 끝점
pts = [(S * .27, S * .56), (S * .40, S * .45), (S * .52, S * .51), (S * .72, S * .31)]
d.line(pts, fill='white', width=round(S * .055), joint='curve')
for x, y in pts[:1]:
    r = S * .0275
    d.ellipse([x - r, y - r, x + r, y + r], fill='white')
x, y = pts[-1]
r = S * .055
d.ellipse([x - r, y - r, x + r, y + r], fill=light, outline='white', width=round(S * .02))

for size in (180, 192, 512):
    img.resize((size, size), Image.LANCZOS).save(out / f'icon-{size}.png', optimize=True)
    print('saved', size)

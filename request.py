import io
import json
from pathlib import Path
import requests
from PIL import Image

root = Path(__file__).parent
meta = json.loads((root / 'results.json').read_text())
for n in (1, 2, 3):
    data = dict(meta['settings'], model=meta['model'], n=n)
    response = requests.post('http://127.0.0.1:8090/v1/images/edits', data=data,
        files={'image': ('input.png', (root / 'input.png').read_bytes(), 'image/png')}, timeout=480)
    print(n, response.status_code)
    if not response.ok:
        print(response.text[:500])
        break
    import base64
    items = response.json()['data']
    assert len(items) == 3*n
    for item in items:
        image = Image.open(io.BytesIO(base64.b64decode(item['b64_json'])))
        image.load()
        assert image.size == (640, 640) and image.mode == 'RGBA'
    print(len(items), '640x640 RGBA images')

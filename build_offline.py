"""Rebuild this project's standalone page with Python's standard library."""
from pathlib import Path
from base64 import b64encode
import re

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'browser_source'
def read(name):
    return (WEB / name).read_text(encoding='utf-8')
def encode(name):
    return b64encode((WEB / name).read_bytes()).decode('ascii')

def build():
    # The modules in this demo use named imports only. Include them in dependency order.
    modules = []
    for name in ['filters.mjs', 'mfcc.mjs', 'normalize.mjs', 'model.mjs', 'app.mjs']:
        if not (WEB / name).is_file():
            continue
        source = re.sub(r'^import\s+\{[^}]+\}\s+from [^;]+;\s*', '', read(name), flags=re.M)
        source = re.sub(r'^export ', '', source, flags=re.M)
        if name == 'model.mjs' and (WEB / 'weights.bin').exists():
            weights = encode('weights.bin')
            a, b = source.index('async function loadWeights()'), source.index('function reader(')
            source = source[:a] + """
async function loadWeights() {
  if (!pending) {
    const data = atob('""" + weights + """');
    const bytes = new Uint8Array(data.length);
    for (let i=0; i<data.length; i++) bytes[i] = data.charCodeAt(i);
    pending = new Float32Array(bytes.buffer);
  }
  return pending;
}
""" + source[b:]
        modules.append('// ' + name + '\n' + source)
    script = '(() => {\n"use strict";\n' + '\n'.join(modules) + '\n})();'
    assert 'fetch(' not in script and '</script' not in script.lower()
    style = read('style.css').replace('./geist.woff2', 'data:font/woff2;base64,'+encode('geist.woff2'))
    html = read('index.html').replace('href="./icon.svg"', 'href="data:image/svg+xml;base64,'+encode('icon.svg')+'"')
    html = html.replace('class="brand" href="./"', 'class="brand" href="#workspace"')
    html = html.replace('<link rel="stylesheet" href="./style.css">', '<style>'+style+'</style>')
    html = html.replace('<script type="module" src="./app.mjs"></script>', '<script>'+script+'</script>')
    assert '<script>' in html and 'href="./' not in html and 'src="./' not in html
    (ROOT / 'START_HERE.html').write_bytes(html.encode('utf-8'))

if __name__ == '__main__':
    build()

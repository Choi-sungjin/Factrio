"""OpenAI API 키 입력 페이지 (127.0.0.1 전용). 붙여 넣은 키를 ~/.config/openai.env(권한 600)에 저장하고
gpt-6.2-astra·gpt-6.2-sol 접근 여부(무료 GET /v1/models/...)의 HTTP 상태 코드만 보여 준다. 키는 출력·기록하지 않는다.
사용: python3 key_form.py [포트=8765]
"""
import html
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
ENV = Path.home() / '.config/openai.env'

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>OpenAI 키 저장</title>
<style>body{{font-family:sans-serif;max-width:560px;margin:40px auto;padding:0 16px;line-height:1.6}}
input{{width:100%;padding:10px;font-size:16px;box-sizing:border-box}}button{{margin-top:12px;padding:10px 20px;font-size:16px}}
.ok{{color:#0a7}}.bad{{color:#c33}}code{{background:#eee;padding:1px 4px}}</style></head><body>
<h2>OpenAI API 키 저장</h2>{body}</body></html>"""

FORM = """<p>platform.openai.com/api-keys 에서 만든 키(<code>sk-</code>로 시작)를 붙여 넣고 저장을 누르세요.
키는 이 컴퓨터의 <code>~/.config/openai.env</code>(권한 600)에만 저장됩니다.</p>
<form method="post"><input type="password" name="key" autocomplete="off" autofocus placeholder="sk-..."><br>
<button type="submit">저장</button></form>"""


def check(key, model):
    req = urllib.request.Request(f'https://api.openai.com/v1/models/{model}', headers={'Authorization': f'Bearer {key}'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return f'연결 실패 ({type(e).__name__})'


class H(BaseHTTPRequestHandler):
    def _send(self, body):
        data = PAGE.format(body=body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(FORM)

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        key = urllib.parse.parse_qs(self.rfile.read(n).decode()).get('key', [''])[0].strip()
        if not key:
            self._send('<p class="bad">입력이 비어 있습니다.</p>' + FORM)
            return
        ENV.parent.mkdir(parents=True, exist_ok=True)
        old = os.umask(0o077)
        try:
            ENV.write_text(f'OPENAI_API_KEY={key}\n')
        finally:
            os.umask(old)
        os.chmod(ENV, 0o600)
        rows = []
        for m in ('gpt-6.2-astra', 'gpt-6.2-sol'):
            code = check(key, m)
            cls = 'ok' if code == 200 else 'bad'
            rows.append(f'<li><code>{m}</code>: <b class="{cls}">HTTP {html.escape(str(code))}</b></li>')
        del key
        print('키를 저장했습니다(내용은 출력하지 않음). 모델 확인:', ' '.join(r.split('<b')[1][:30] for r in rows), flush=True)
        self._send('<p class="ok">저장했습니다.</p><ul>' + ''.join(rows) +
                   '</ul><p>200이면 사용 가능합니다. 401이면 키가 틀렸고, 404면 그 모델 권한이 없는 것입니다. '
                   '다시 저장하려면 <a href="/">처음으로</a>.</p>')

    def log_message(self, *a):  # 요청 내용을 기록하지 않는다
        pass


if __name__ == '__main__':
    print(f'키 입력 페이지: http://127.0.0.1:{PORT}', flush=True)
    HTTPServer(('127.0.0.1', PORT), H).serve_forever()

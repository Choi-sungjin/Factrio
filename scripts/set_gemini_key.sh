#!/usr/bin/env bash
# Gemini API 키를 화면에 보이지 않게 입력받아 ~/.config/gemini.env (권한 600)에 저장한다.
# 저장한 키로 무료 모델 목록 조회(GET /v1beta/models)를 해서 상태 코드와 Neon 계열 모델 이름만 보여 준다(키는 출력하지 않음).
set -e
mkdir -p ~/.config
read -rsp "Gemini API 키를 붙여 넣고 Enter (화면에 안 보임): " KEY
echo
if [ -z "$KEY" ]; then
  echo "입력이 비어 있어 저장하지 않았습니다."
  exit 1
fi
umask 077
printf 'GEMINI_API_KEY=%s\n' "$KEY" > ~/.config/gemini.env
chmod 600 ~/.config/gemini.env
echo "저장했습니다: ~/.config/gemini.env (권한 600)"
TMP=$(mktemp)
CODE=$(curl -s -o "$TMP" -w '%{http_code}' --max-time 20 -H "x-goog-api-key: $KEY" \
  "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000" || echo "연결 실패")
unset KEY
echo "  모델 목록 조회: HTTP $CODE (200이면 키 사용 가능)"
if [ "$CODE" = "200" ]; then
  python3 - "$TMP" <<'PY'
import json, sys
names = [(m['name'].split('/')[-1], m.get('displayName', '')) for m in json.load(open(sys.argv[1])).get('models', [])]
neon = [n for n in names if 'neon' in (n[0] + n[1]).lower()]
print('  Neon 계열 모델:' if neon else '  이름에 neon이 들어간 모델이 없습니다. gemini-4 계열:')
for n, d in (neon or [n for n in names if n[0].startswith('gemini-4')]):
    print(f'    {n}  ({d})')
PY
fi
rm -f "$TMP"
echo "끝났습니다. 이 탭은 닫아도 됩니다."

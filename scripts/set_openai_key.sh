#!/usr/bin/env bash
# OpenAI API 키를 화면에 보이지 않게 입력받아 ~/.config/openai.env (권한 600)에 저장한다.
# 저장한 키로 두 모델에 접근되는지 무료 조회(GET /v1/models/...)로 상태 코드만 확인한다(키는 출력하지 않음).
set -e
mkdir -p ~/.config
read -rsp "OpenAI API 키를 붙여 넣고 Enter (화면에 안 보임): " KEY
echo
if [ -z "$KEY" ]; then
  echo "입력이 비어 있어 저장하지 않았습니다."
  exit 1
fi
umask 077
printf 'OPENAI_API_KEY=%s\n' "$KEY" > ~/.config/openai.env
chmod 600 ~/.config/openai.env
echo "저장했습니다: ~/.config/openai.env (권한 600)"
for M in gpt-6.2-astra gpt-6.2-sol; do
  CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -H "Authorization: Bearer $KEY" "https://api.openai.com/v1/models/$M" || echo "연결 실패")
  echo "  $M 접근 확인: HTTP $CODE (200이면 사용 가능)"
done
unset KEY
echo "끝났습니다. 이 탭은 닫아도 됩니다."

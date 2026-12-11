#!/bin/bash
# pa18 주소를 유니캐스트 피어로 넣은 CycloneDDS 설정을 만들고 경로를 찍는다.
# Wi-Fi가 멀티캐스트 탐색을 자주 막아(12-08: 새로 켠 노드가 pa18 토픽을 하나도 못 찾음) 피어를 직접 적는다.
IP="$(getent ahostsv4 "${PA18_HOST_NAME:-pa18.local}" | awk 'NR==1{print $1}')"
[ -n "$IP" ] || { echo "pa18.local 주소를 못 찾음" >&2; exit 1; }
OUT="${HOME}/.cache/factrio/cyclonedds_pa18_peer.xml"
mkdir -p "$(dirname "$OUT")"
cat > "$OUT" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain Id="any">
    <General><Interfaces><NetworkInterface name="${PC_WIFI_IF:-wlp128s20f3}" presence_required="false"/></Interfaces></General>
    <Discovery>
      <Peers><Peer address="$IP"/></Peers>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>40</MaxAutoParticipantIndex>
    </Discovery>
    <Internal><SocketReceiveBufferSize min="4MiB"/></Internal>
  </Domain>
</CycloneDDS>
XML
echo "$OUT"

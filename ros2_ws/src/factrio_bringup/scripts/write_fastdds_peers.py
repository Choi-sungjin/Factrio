#!/usr/bin/env python3
"""Generate FastDDS XML profile with explicit unicast initialPeersList (IPv4 or IPv6)."""

import argparse
from pathlib import Path

OUT_PATH = Path("/tmp/astra_fastdds_peers.xml")


def _dedup(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        s = item.strip().split("%")[0]
        if s and s not in out:
            out.append(s)
    return out


def parse_args() -> tuple[list[str], list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--local", nargs="*", default=[])
    parser.add_argument("--peers", nargs="*", default=[])
    parser.add_argument("positional", nargs="*")
    ns = parser.parse_args()
    local_ips = _dedup(ns.local)
    peer_ips = _dedup(ns.peers if ns.peers else ns.positional)
    return local_ips, peer_ips


def main() -> None:
    local_ips, peer_ips = parse_args()
    if local_ips:
        use_v6 = all(":" in p for p in local_ips)
    else:
        use_v6 = any(":" in p for p in peer_ips)

    if use_v6:
        local_non_lo = [p for p in local_ips if ":" in p and p != "::1"][:2]
        unicast_ips = local_non_lo + ["::1"]
        peers = [p for p in peer_ips if ":" in p]
        for lip in unicast_ips:
            if lip not in peers:
                peers.append(lip)
        tag = "udpv6"
    else:
        unicast_ips = []
        peers = _dedup([p for p in (local_ips + peer_ips) if ":" not in p] + ["127.0.0.1"])
        tag = "udpv4"

    domain_id = 42
    base_port = 7400 + 250 * domain_id + 10
    locators = []
    for pid in range(24):
        port = base_port + 2 * pid
        for ip in peers:
            locators.append(
                f"          <locator><{tag}><address>{ip}</address><port>{port}</port></{tag}></locator>"
            )

    transport_block = ""
    rtps_transport = ""
    if use_v6:
        transport_block = """    <transport_descriptors>
      <transport_descriptor>
        <transport_id>astra_udpv6</transport_id>
        <type>UDPv6</type>
      </transport_descriptor>
    </transport_descriptors>
"""
        rtps_transport = """        <userTransports>
          <transport_id>astra_udpv6</transport_id>
        </userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
"""

    default_unicast = ""
    meta_unicast = ""
    if unicast_ips:
        u_locs = "\n".join(
            f"          <locator><{tag}><address>{ip}</address><port>0</port></{tag}></locator>"
            for ip in unicast_ips
        )
        default_unicast = f"""        <defaultUnicastLocatorList>
{u_locs}
        </defaultUnicastLocatorList>
"""
        m_locs = "\n".join(
            f"            <locator><{tag}><address>{ip}</address><port>0</port></{tag}></locator>"
            for ip in unicast_ips
        )
        meta_unicast = f"""          <metatrafficUnicastLocatorList>
{m_locs}
          </metatrafficUnicastLocatorList>
"""

    xml = f"""<?xml version="1.0" encoding="UTF-8" ?>
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
{transport_block}    <participant profile_name="astra_unicast_peers" is_default_profile="true">
      <rtps>
{rtps_transport}{default_unicast}        <builtin>
{meta_unicast}          <initialPeersList>
{chr(10).join(locators)}
          </initialPeersList>
        </builtin>
      </rtps>
    </participant>
  </profiles>
</dds>
"""
    OUT_PATH.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    main()

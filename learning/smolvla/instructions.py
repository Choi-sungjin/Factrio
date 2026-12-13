"""SmolVLA 고정 지시문 집합. 학습 데이터·추론 서버·미션 노드가 모두 이 문장만 쓴다.

VLA는 팔 동작만 맡는다(순찰·찾기·태그는 다른 계층). 문장을 고정해 두면 언어 쪽 흔들림 없이
시연 파인튜닝만으로 품질을 맞출 수 있다.

  집기   pick the can | pick the bottle | pick the carton
  넣기   place in the can bin | place in the plastic bin | place in the paper bin
  던지기 throw into the can bin | throw into the plastic bin | throw into the paper bin

물체 종류(kind)는 can·bottle·carton, 수거함은 종류마다 하나로 고정(can→can, bottle→plastic, carton→paper).
"""
import re

KINDS = ('can', 'bottle', 'carton')
BIN_OF = {'can': 'can', 'bottle': 'plastic', 'carton': 'paper'}
KIND_OF_BIN = {v: k for k, v in BIN_OF.items()}
SKILLS = ('pick', 'place', 'throw')


def instruction(skill: str, kind: str) -> str:
    if kind not in BIN_OF:
        raise ValueError(f'모르는 종류: {kind}')
    if skill == 'pick':
        return f'pick the {kind}'
    if skill == 'place':
        return f'place in the {BIN_OF[kind]} bin'
    if skill == 'throw':
        return f'throw into the {BIN_OF[kind]} bin'
    raise ValueError(f'모르는 기술: {skill}')


ALL = tuple(instruction(s, k) for s in SKILLS for k in KINDS)

# 예전 문장(trash_run 교사, brain_mission_node의 kind_task)을 고정 문장으로 바꿔 준다.
_ALIASES = {
    'pick up the can': 'pick the can',
    'pick up the plastic bottle': 'pick the bottle',
    'pick up the bottle': 'pick the bottle',
    'pick up the paper carton': 'pick the carton',
    'pick up the carton': 'pick the carton',
    'put the can in the bin': 'place in the can bin',
    'put the plastic bottle in the bin': 'place in the plastic bin',
    'put the paper carton in the bin': 'place in the paper bin',
}
_BIN_WORDS = {'binpet': 'plastic', 'bincan': 'can', 'binpaper': 'paper', 'pet': 'plastic', 'plastic': 'plastic',
              'can': 'can', 'paper': 'paper'}


def canonical(text: str) -> str:
    """아무 문장이나 고정 지시문으로. 못 맞추면 ValueError(엉뚱한 문장으로 팔을 움직이지 않게)."""
    t = ' '.join(str(text).strip().lower().split()).rstrip('.')
    if t in ALL:
        return t
    if t in _ALIASES:
        return _ALIASES[t]
    m = re.match(r'(?:overhead )?throw .*?into (?:the )?(\w+)', t)
    if m and m.group(1) in _BIN_WORDS:
        return f'throw into the {_BIN_WORDS[m.group(1)]} bin'
    raise ValueError(f'고정 지시문이 아님: {text!r} (허용: {", ".join(ALL)})')


if __name__ == '__main__':
    print('\n'.join(ALL))

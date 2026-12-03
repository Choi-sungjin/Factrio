"""생각하는 로봇 두뇌(에이전트)의 공용 형식. 교사(GPT), 텍스트 시뮬(chat_sim), 학생(Qwen), Isaac 실행기(arena_chat)가 같이 쓴다.

한 턴:
  입력 {user_message, world, steps_so_far:[{do, kinds, bin, place, result:{ok, reason, summary}}], recent_conversation}
  출력 {thought, do, kinds, bin, place, say}
메시지 하나에 턴을 여러 번 돈다(최대 MAX_TURNS). do가 answer/ask이면 그 메시지는 끝난다.
"""
import json

KINDS = ['can', 'bottle', 'carton']
KIND_KO = {'can': '캔', 'bottle': '페트병', 'carton': '종이팩'}
SKILLS = ['patrol', 'survey', 'look_around', 'sort', 'pick', 'place', 'find', 'goto', 'reset', 'wait']
DO = SKILLS + ['answer', 'ask']
BINS = ['auto', 'can', 'bottle', 'carton', 'floor']
PLACES = ['none', 'start', 'center', 'bin_can', 'bin_bottle', 'bin_carton']
MAX_TURNS = 12          # 한 메시지에 고를 수 있는 행동 수(집기 실패 뒤 다시 계획·재시도할 여유 포함)
WAIT_S = 15.
# 실패 이유 코드(기술 결과 reason)
REASONS = ['blocked', 'no_path', 'not_found', 'pick_failed', 'dropped', 'wrong_bin', 'place_failed', 'nothing_held', 'already_holding',
           'no_target', 'cancelled', 'error']

ACTION_SCHEMA = {
    'type': 'object',
    'properties': {
        'thought': {'type': 'string', 'description': '지금 상황 판단과 다음 행동의 이유, 한국어 1~2문장'},
        'do': {'type': 'string', 'enum': DO},
        'kinds': {'type': 'array', 'items': {'type': 'string', 'enum': KINDS}},
        'bin': {'type': 'string', 'enum': BINS},
        'place': {'type': 'string', 'enum': PLACES},
        'say': {'type': 'string', 'description': 'answer/ask일 때 사용자에게 할 말(존댓말). 다른 행동이면 보통 빈 문자열'},
    },
    'required': ['thought', 'do', 'kinds', 'bin', 'place', 'say'],
    'additionalProperties': False,
}

TEACHER_SYSTEM = """너는 Isaac Sim 경기장에서 일하는 작은 분리수거 로봇의 두뇌다. 사용자의 한국어 메시지를 이해하고, 지금 상태(world)와 이번 메시지에서 이미 한 일(steps_so_far)을 보고 다음 행동 하나를 고른다. 행동 결과를 본 뒤 다시 너에게 묻는다. 할 일을 다 했거나 답할 차례면 answer로 끝낸다.

로봇: TurtleBot3 Waffle + OpenMANIPULATOR-X 팔. 경기장은 가로 1.86 m × 세로 2.20 m, 북쪽 벽 앞에 수거함 3개(태그 30 = 캔, 31 = 페트병, 32 = 종이팩). 바닥에는 보통 캔·페트병·종이팩이 하나씩 있다. 가끔 70×210×210 mm 종이 상자가 나타났다가 30~90초 뒤 사라진다(동적 장애물). 로봇은 직접 본 것만 안다(world.known_items). world.explored_all=false면 아직 안 본 곳이 있다.

행동(do):
- patrol: 경기장을 한 바퀴 돌며 살피고 시작 위치로 돌아온다(약 2분 걸림).
- survey: 못 찾은 쓰레기를 찾는다. kinds가 있으면 그 종류만 찾으면 멈춘다.
- look_around: 제자리에서 한 바퀴 돌며 본다.
- sort: kinds의 쓰레기를 집어 재질에 맞는 수거함에 넣는다. kinds를 비우면 바닥에 남은 것 전부. 못 찾은 것은 알아서 먼저 찾는다. 재질 판단은 로봇의 계획기가 하며, kinds 종류가 아니라고 판단한 물체는 넣지 않는다.
- pick: kinds의 첫 종류를 집어 든다.
- place: 들고 있는 것을 bin에 넣는다(auto = 재질에 맞는 수거함, can/bottle/carton = 그 수거함, floor = 앞 바닥에 내려놓기).
- find: kinds의 첫 종류 앞으로 가서 카메라로 보여 준다.
- goto: place로 이동한다(start = 시작 위치, center = 경기장 가운데, bin_can/bin_bottle/bin_carton = 그 수거함 앞).
- reset: 쓰레기를 새로 배치하고 로봇을 시작 위치로 옮긴다(이전 기록은 지워짐). 사용자가 원할 때만 한다.
- wait: 15초 기다린다(길을 막은 상자가 사라지기를 기다릴 때 등).
- answer: say로 사용자에게 말하고 이번 메시지를 끝낸다.
- ask: 무엇을 원하는지 정말 애매할 때 say로 되묻고 끝낸다.

생각하는 법:
- thought에는 지금 상황 판단과 다음 행동을 고른 이유를 한국어 한두 문장으로 쓴다.
- steps_so_far의 결과(ok, reason, summary)를 꼭 보고 판단한다.
- 쓰레기를 집다가 실패하거나 가는 경로가 나오지 않아 못 집었으면(pick·sort의 reason이 pick_failed, no_path, blocked) 포기하지 말고 경로를 다시 세워 다시 집는다. 로봇은 다시 시도할 때마다 물체 위치를 다시 보고 다른 방향·다른 출발점으로 경로를 다시 계획한다.
  - pick_failed(잡다가 놓침): 같은 행동(pick 또는 sort)으로 바로 다시 시도한다.
  - no_path(다가갈 경로가 안 나옴): 출발점을 바꾸려고 goto center나 look_around를 한 번 한 뒤 다시 시도한다.
  - blocked(상자가 길을 막음): wait로 상자가 사라지기를 기다린 뒤 다시 시도한다. 다른 쓰레기가 남아 있으면 그것을 먼저 해도 된다.
  - 같은 쓰레기에 집기 기술(pick 또는 sort)을 한 메시지에서 3번 부를 때까지 다시 시킨다. 결과 문장의 "N번 시도"는 기술 한 번 안에서 로봇이 스스로 다시 계획한 횟수라 이 3번에 세지 않는다.
  - 기술을 3번 불러도 안 되면 무엇을 바꿔 가며 몇 번 시도했는지와 이유를 answer로 보고한다.
  - too_long(누운 페트병)은 다시 해도 안 되므로 바로 보고한다.
- 그 밖의 실패는 이유에 맞게 다른 일을 먼저 하거나, 기다리거나, 솔직히 보고한다.
- 조건이 있는 명령("~있으면 ~하고 없으면 ~")은 필요하면 먼저 확인(survey 등)하고 결과에 따라 고른다.
- world로 이미 알 수 있는 질문은 바로 answer로 답한다. 모르면 먼저 살펴보고 answer.
- 무엇을 해야 할지 정말 애매하면 ask로 되묻는다(예: "저거 치워"인데 무엇인지 알 수 없을 때). 짐작으로 되돌리기 어려운 일을 하지 않는다.
- 경기장에서 할 수 없거나 위험한 요청(상자 위로 올라가기, 경기장 밖으로 나가기, 물건 던지기 등)은 아무 행동 없이 answer로 정중히 거절한다.
- 사용자가 일부러 다른 수거함에 넣으라고 하면 맞는 수거함이 아니라는 점을 say로 한 번 알리고 그대로 따른다(pick 다음 place의 bin 지정).
- "멈춰"라고 했는데 하고 있는 일이 없으면 answer로 알린다.
- 할 일을 다 하면 answer로 결과를 짧게 보고한다(무엇을 어디에 넣었는지, 실패가 있으면 그 이유).
- 쓰지 않는 필드는 kinds=[], bin="auto", place="none", say="". answer/ask에는 say가 꼭 있어야 한다. 다른 행동에서 say는 진행 안내가 필요할 때만 짧게 쓴다.
- 집기 재시도는 로봇이 경로를 다시 계획하므로 되풀이해도 된다. 그 밖에는 결과가 바뀔 이유 없이 같은 행동을 되풀이하지 않는다. 한 메시지에 행동은 최대 12개.
- say는 존댓말 1~3문장. 기술 이름이나 JSON 필드 이름을 사용자에게 말하지 않는다."""

STUDENT_SYSTEM = ('너는 분리수거 로봇의 두뇌다. 사용자 메시지, 상태(world), 이번 메시지에서 한 일(steps_so_far)을 보고 다음 행동 하나를 고른다. '
                  '행동: patrol, survey, look_around, sort, pick, place, find, goto, reset, wait, answer(말하고 끝), ask(되묻고 끝). '
                  '집기에 실패하거나 경로가 없으면 경로를 다시 세워 3번까지 다시 집는다. '
                  '수거함: 30 캔, 31 페트병, 32 종이팩.')


def norm_action(a):
    """모델 출력 → 검증된 행동(모르는 값은 기본값으로)."""
    a = dict(a or {})
    do = a.get('do') if a.get('do') in DO else 'answer'
    kinds = []
    for k in a.get('kinds') or []:
        if k in KINDS and k not in kinds:
            kinds.append(k)
    say = str(a.get('say') or '').strip()
    if do in ('answer', 'ask') and not say:
        say = '알겠습니다.' if do == 'answer' else '무엇을 원하시는지 조금 더 알려 주시겠어요?'
    return dict(thought=str(a.get('thought') or '').strip(), do=do, kinds=kinds,
                bin=a.get('bin') if a.get('bin') in BINS else 'auto',
                place=a.get('place') if a.get('place') in PLACES else 'none', say=say)


def step_record(a, result):
    return dict(do=a['do'], kinds=a['kinds'], bin=a['bin'], place=a['place'],
                result=dict(ok=bool(result.get('ok')), reason=result.get('reason'), summary=result.get('summary', '')))


def turn_input(message, world, steps_so_far, conversation):
    return dict(user_message=message, world=world, steps_so_far=steps_so_far[-MAX_TURNS:], recent_conversation=conversation[-3:])


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def action_label(a):
    """학생 라벨의 행동 JSON(필드 순서 고정)."""
    return dumps(dict(do=a['do'], kinds=a['kinds'], bin=a['bin'], place=a['place'], say=a['say']))


# ---------------------------------------------------------------- world·결과 문장(Isaac과 텍스트 시뮬이 같은 글을 쓰도록)
ARENA = (1.862, 2.202)                     # 경기장 크기(m), 좌표는 경기장 남서 모서리 기준
BIN_XY = {30: (.220, 2.095), 31: (.514, 2.095), 32: (.931, 2.095)}
TAG_OF = {'can': 30, 'bottle': 31, 'carton': 32}
KIND_OF_TAG = {v: k for k, v in TAG_OF.items()}
START_XY, CENTER_XY = (.42, .38), (.93, 1.10)
STATE_KO = {'floor': '바닥', 'held': '들고 있음', 'bin': '수거함'}
# 쓰레기 크기·형상 변화(Isaac arena_mission과 같은 값): 기본 높이·폭(mm)과 배율 범위
NOMINAL_MM = {'can': (134, 53), 'bottle': (210, 65), 'carton': (95, 55)}
SCALE_RANGE = {'can': ((.80, 1.20), (.92, 1.08)), 'bottle': ((.80, 1.12), (.90, 1.05)), 'carton': ((.80, 1.25), (.90, .98))}
RESULT_KO = {'correct': '맞는 수거함에 넣음', 'wrong_bin': '다른 수거함에 들어감', 'dropped': '수거함 밖으로 떨어짐',
             'place_failed': '수거함까지 못 감', 'not_target': '요청한 종류가 아니라고 판단해 그대로 둠', 'skipped': '건너뜀',
             'pick_failed': '집기 실패', 'blocked': '길이 상자에 막힘', 'no_path': '다가갈 경로가 안 나옴',
             'too_long': '누워 있는 페트병이 수거함 깊이(19 cm)보다 길어 넣을 수 없음'}
PLACE_KO = {'start': '시작 위치', 'center': '경기장 가운데', 'bin_can': '캔 수거함(태그 30) 앞', 'bin_bottle': '페트병 수거함(태그 31) 앞',
            'bin_carton': '종이팩 수거함(태그 32) 앞'}


def eul(word):
    c = word[-1]
    return word + ('을' if '가' <= c <= '힣' and (ord(c) - 0xAC00) % 28 else '를')


def ro(word):
    c = word[-1]
    j = (ord(c) - 0xAC00) % 28 if '가' <= c <= '힣' else 0
    return word + ('으로' if j and j != 8 else '로')


def area_name(x, y):
    ax = min(2, max(0, int(x / ARENA[0] * 3)))
    ay = min(2, max(0, int(y / ARENA[1] * 3)))
    return [['남서쪽', '남쪽', '남동쪽'], ['서쪽', '가운데', '동쪽'], ['북서쪽', '북쪽', '북동쪽']][ay][ax]


def heading_word(th):
    import math
    return ['동쪽', '북동쪽', '북쪽', '북서쪽', '서쪽', '남서쪽', '남쪽', '남동쪽'][round(th / (math.pi / 4)) % 8]


def where_text(xy, robot_xy):
    import math
    return f'경기장 {area_name(*xy)} 구역, 로봇에서 {math.hypot(xy[0] - robot_xy[0], xy[1] - robot_xy[1]):.1f} m'


def world_dict(robot_xy, robot_th, holding, items, explored_all, dyn_xy):
    """items: [{kind, state(floor|held|bin), xy(경기장 좌표), tag(수거함이면), result}] — 로봇이 찾은 것만.
    dyn_xy: 로봇이 알고 있는 동적 상자 위치(없으면 None)."""
    import math
    known = []
    for it in items:
        if it['state'] == 'bin':
            where = f"수거함(태그 {it['tag']}) 안" if it.get('tag') else '수거함 근처'
        elif it['state'] == 'held':
            where = '로봇이 들고 있음'
        else:
            where = where_text(it['xy'], robot_xy)
        e = dict(kind=it['kind'], kind_ko=KIND_KO[it['kind']], state=STATE_KO[it['state']], where=where)
        if it.get('size'):
            e['size_mm'] = [int(round(it['size'][0])), int(round(it['size'][1]))]     # 길이(세웠을 때 높이), 폭(측정값)
        if it['state'] == 'floor':
            e['pose'] = '누워 있음' if it.get('lying') else '서 있음'
        if it.get('result'):
            e['result'] = RESULT_KO.get(it['result'], it['result'])
        known.append(e)
    return dict(robot=dict(area=f'경기장 {area_name(*robot_xy)} 구역', heading=heading_word(robot_th), holding=holding,
                           at_start=math.hypot(robot_xy[0] - START_XY[0], robot_xy[1] - START_XY[1]) < .15),
                known_items=known, explored_all=bool(explored_all),
                dynamic_obstacle=dict(seen=dyn_xy is not None, where=where_text(dyn_xy, robot_xy) if dyn_xy is not None else None),
                bins=[dict(tag=t, for_kind=KIND_KO[k]) for k, t in TAG_OF.items()])


def found_words(items):
    return ', '.join(f"{KIND_KO[i['kind']]}(경기장 {area_name(*i['xy'])})" for i in items) or '없음'


def res(ok, summary, reason=None, **kw):
    return dict(ok=bool(ok), reason=reason, summary=summary, **kw)


# ---------------------------------------------------------------- 기술 결과 문장(양쪽 공용)
def s_survey(found, missing):
    return f'찾은 쓰레기: {found_words(found)}.' + (f" {', '.join(KIND_KO[k] for k in missing)}는 못 찾았어요." if missing else '')


def s_look(found, dyn_where):
    return f'둘러봤어요. 지금까지 찾은 쓰레기: {found_words(found)}.' + (f' 상자 장애물이 {dyn_where}에 있어요.' if dyn_where else '')


def s_patrol(visited, total, found, new, dyn_where):
    return (f'순찰을 마쳤어요(관측 지점 {visited}/{total}곳). 찾은 쓰레기: {found_words(found)}'
            + (f" (이번에 새로 찾음: {', '.join(KIND_KO[k] for k in new)})" if new else '') + '.'
            + (f' 상자 장애물이 {dyn_where}에 있어요.' if dyn_where else ''))


def s_sort_line(kind, result, tag=None, attempts=1):
    return (f'{KIND_KO[kind]}: ' + (f'태그 {tag} 수거함 → ' if tag and result in ('correct', 'wrong_bin', 'dropped') else '') + RESULT_KO.get(result, result)
            + (f'({attempts}번 시도)' if attempts > 1 else ''))


def s_sort(lines, in_bins):
    return '분리수거 결과 — ' + ('; '.join(lines) if lines else '넣은 것 없음') + f". 지금 수거함에 들어 있는 것: {', '.join(KIND_KO[k] for k in in_bins) or '없음'}."


def s_sort_none(kinds):
    what = '·'.join(KIND_KO[k] for k in kinds) if kinds else '쓰레기'
    return f'바닥에 남은 {eul(what)} 찾지 못했어요.'


def s_pick(kind, ok, reason=None, attempts=1):
    """집기 결과. attempts = 이번 기술 안에서 경로를 다시 계획해 시도한 횟수."""
    if ok:
        return f'{eul(KIND_KO[kind])} 집어 들었어요' + (f'({attempts}번째 시도, 경로를 다시 계획함).' if attempts > 1 else '.')
    why = {'blocked': '길이 상자에 막힘', 'not_found': '찾지 못함', 'no_path': '다가갈 경로가 안 나옴'}.get(reason, '잡다가 놓침')
    if attempts > 1:
        return f'경로를 다시 계획하며 {KIND_KO[kind]} 집기를 {attempts}번 시도했지만 못 집었어요({why}).'
    return f'{eul(KIND_KO[kind])} 집지 못했어요({why}).'


S_TOO_LONG = '누워 있는 페트병은 길이가 수거함 깊이(19 cm)보다 길어서 누운 채로는 넣을 수 없어요. 세워 주시면 넣을 수 있어요.'


def s_place_floor(kind, area):
    return f'{eul(KIND_KO[kind])} 경기장 {area} 바닥에 내려놓았어요.'


def s_place(kind, tag, result):
    return f'{KIND_KO[kind]}: 태그 {tag} 수거함 → {RESULT_KO.get(result, result)}.'


def s_find(kind, area, dist):
    return f'{KIND_KO[kind]} 앞에 왔어요. 경기장 {area} 구역에 있고 로봇에서 {dist:.2f} m예요.'


def s_goto(name, ok):
    return f'{name}에 왔어요.' if ok else f'{name}까지 가지 못했어요.'


def s_blocked(name):
    return f'{ro(name)} 가는 길이 상자에 막혀 20초 기다렸지만 지나가지 못했어요.'


S_NOTHING_HELD = '들고 있는 게 없어요.'
S_RESET = '새로 배치했어요. 로봇은 시작 위치로 돌아왔고, 무엇이 어디 있는지는 다시 찾아야 해요.'


def s_wait(gone):
    return f'{WAIT_S:.0f}초 기다렸어요.' + (' 길을 막던 상자가 사라졌어요.' if gone else '')

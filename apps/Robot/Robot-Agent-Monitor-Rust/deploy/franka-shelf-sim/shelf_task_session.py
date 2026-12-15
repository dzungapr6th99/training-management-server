"""Franka shelf picking task session: an order -> a plan -> pick commands -> the robot runs them one by one.

Business flow of a bin-picking cell (Isaac Sim check of the robot-agent's VLA executor):

    order  "bữa sáng"                                    (operator, from the Robot Agent Monitor page or this console)
    plan   breakfast = coffee can + cracker box          (scenario table + strict patterns; no VLM planner yet)
    lookup coffee can -> bin row 2, column 1             (the cell's stock map: which item sits in which bin)
    cmds   1. pick the coffee can from the bin in row 2, column 1
           2. pick the cracker box from the bin in row 4, column 2
    run    cmd 1: BT parks at the bin -> skill picks -> BT carries to the tote, releases -> home
           cmd 2: the same, from home

The planner only accepts what it can do: a scenario name ("bữa sáng", "chuẩn bị bữa trưa") or a pick of named
catalogue items ("lấy lon súp và hộp đường"). Anything else is refused as not supported, with the closest supported
commands as suggestions.

Executors (--executor):
  expert  the scripted expert of shelf_local_sim.py (expert_grip): the reference, always picks the named item
  policy  a SmolVLA checkpoint does the in-bin skill (shelf_local_sim.policy_skill), either
            --checkpoint <pretrained_model>   served by policy_server.py on this machine (started here), or
            --agent-url <robot-agent>/api/vla --agent-profile <id> --agent-version <v>
                                              the bundle deployed on Robot-Agent-Monitor (ROS namespace franka_sim)

Scene: presets (fixed stock layouts) and the noise of an evaluation suite (E01 none, E02 position jitter, E04 items
behind, E07 lighting, E08 mass / friction, C1, C2 combined), at the dev level (10-90) or the test level (0-10 / 90-100).

Control API (--http-port, 127.0.0.1 only), used by the Panda arm page of Robot-Agent-Monitor-Frontend:
    GET  /api/state                    scene, stock, tote, executor, the running order and its plan; inventory: every
                                       copy on the shelf ([row, column, lane, picked]), available / out_of_stock
    GET  /api/catalog                  scenarios, items, suites, presets, example commands
    POST /api/plan     {text}          check an order: 200 plan, 422 not supported (+ suggestions)
    POST /api/orders   {text}          run an order (202), 409 while the robot is busy
    POST /api/scene    {preset, suite, level}   rebuild the shelf (202)
    POST /api/demo     {id}            a demo preset: scene + order
    POST /api/cancel                   skip the commands after the running one
    GET  /api/models                   'expert' + the checkpoints of this task (SmolVLA on a shelf_local dataset with
                                       this sim's cameras / state / action), with their latest E01 score
    POST /api/executor {id}            switch: 'expert' or 'run/step' (reloads policy_server.py, ~1 min)
    GET  /api/events?after=N           events after N (waits up to 20 s for a new one)
    GET  /api/camera/front.jpg | wrist.jpg   the latest frame; .mjpg: a live MJPEG stream

Run (see README.md):
    $ISAAC_PYTHON shelf_task_session.py --http-port 8765 [--headless]
    $ISAAC_PYTHON shelf_task_session.py --headless --orders "bữa sáng;lấy lon súp và hộp đường" --out <dir>
Paths: --scripts (or $SHELF_SIM_SCRIPTS) = Training-Management-Server/scripts; --train-python (or $TRAIN_PYTHON) =
the python with lerobot, for policy_server.py.
"""
import argparse
import collections
import difflib
import io
import json
import os
import queue
import re
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


# ------------------------------------------------------------------------------------------------ planner (no VLM)
def fold(s):
    """Lower case, no Vietnamese accents (đ -> d), single spaces: 'Bữa  Sáng' == 'bua sang'."""
    s = unicodedata.normalize('NFD', s.lower().replace('đ', 'd'))
    return re.sub(r'\s+', ' ', ''.join(ch for ch in s if unicodedata.category(ch) != 'Mn')).strip()


ITEMS = {  # catalogue item -> (label, what an operator may call it: Vietnamese with or without accents, English)
    'coffee can': ('Lon cà phê', ['lon cà phê', 'lon cafe', 'lon coffee', 'cà phê', 'cafe', 'coffee', 'coffee can']),
    'cracker box': ('Hộp bánh quy', ['hộp bánh quy', 'hộp bánh', 'bánh quy', 'cracker', 'cracker box']),
    'soup can': ('Lon súp', ['lon súp', 'súp cà chua', 'súp', 'soup', 'soup can']),
    'sugar box': ('Hộp đường', ['hộp đường', 'đường', 'sugar', 'sugar box']),
    'pudding box': ('Hộp pudding', ['hộp pudding', 'pudding', 'pudding box']),
    'mustard bottle': ('Chai mù tạt', ['chai mù tạt', 'tương mù tạt', 'mù tạt', 'mustard', 'mustard bottle']),
    'wood block': ('Khối gỗ', ['khối gỗ', 'gỗ', 'wood block']),
    'foam brick': ('Gạch xốp', ['gạch xốp', 'xốp', 'foam brick']),
}
SCENARIOS = {  # order -> items, in picking order
    'bữa sáng': dict(alias=['bữa sáng', 'ăn sáng', 'breakfast'], items=['coffee can', 'cracker box']),
    'bữa trưa': dict(alias=['bữa trưa', 'ăn trưa', 'lunch'], items=['soup can', 'cracker box']),
    'tráng miệng': dict(alias=['tráng miệng', 'món tráng miệng', 'dessert'], items=['pudding box', 'sugar box']),
    'pha cà phê': dict(alias=['pha cà phê', 'pha cafe', 'make coffee'], items=['coffee can', 'sugar box']),
    'hot dog': dict(alias=['hot dog', 'xúc xích'], items=['mustard bottle']),
}
MAX_ITEMS = 4
# the accepted forms, on folded text (lower case, no accents)
POLITE = r'(?:lam on|vui long|giup toi|giup minh|giup|please|nhe|nha|di|voi|nhanh)'
SCENARIO_LEAD = r'(?:chuan bi|lam|soan|don|dat|cho toi|toi muon|prepare|make|order)'
PICK_LEAD = r'(?:lay cho toi|lay ra|lay|boc|gap|nhat|cho toi|dua toi|pick up|pick|get|give me|bring me|fetch)'
SEP = r'(?:\s*,\s*|\s*\+\s*|\s+(?:va|and|roi|then|cung)\s+)'
QTY = r'(?:(?:1|mot|cai|chiec|the|a|an)\s+)?'
ITEM_ALIASES = sorted(((fold(a), item) for item, (_, al) in ITEMS.items() for a in al), key=lambda x: -len(x[0]))
ITEM_RE = '|'.join(re.escape(a) for a, _ in ITEM_ALIASES)
SCEN_ALIASES = sorted(((fold(a), name) for name, sc in SCENARIOS.items() for a in sc['alias']), key=lambda x: -len(x[0]))
SCENARIO_FORM = re.compile(rf'^(?:{SCENARIO_LEAD}\s+)?(?:mon\s+|bua\s+)?(?P<s>{"|".join(re.escape(a) for a, _ in SCEN_ALIASES)})$')
PICK_FORM = re.compile(rf'^(?:{PICK_LEAD}\s+)?{QTY}(?:{ITEM_RE})(?:{SEP}{QTY}(?:{ITEM_RE}))*$')
EXAMPLES = ([f'{name}' for name in SCENARIOS] + [f'chuẩn bị {name}' for name in SCENARIOS] +
            [f'lấy {ITEMS[i][0].lower()}' for i in ITEMS] +
            ['lấy lon súp và hộp đường', 'lấy lon cà phê, hộp bánh quy', 'bốc hộp pudding rồi hộp đường',
             'pick the soup can and the sugar box'])


def normalize(text):
    t = fold(text)
    t = re.sub(r'[.!?;:"\'“”]+', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    t = re.sub(r'^(?:robot|ban|em)\s+(?:oi\s+)?', '', t).strip()
    for _ in range(3):  # polite words at either end: "làm ơn lấy ... nhé"
        t = re.sub(rf'^{POLITE}\s+', '', t)
        t = re.sub(rf'\s+{POLITE}$', '', t)
    return t.strip()


def suggest(text, n=3):
    folded = {fold(e): e for e in EXAMPLES}
    hits = difflib.get_close_matches(normalize(text), list(folded), n=n, cutoff=0.35)
    if not hits:  # by word overlap: an item or scenario word in an unsupported sentence
        words = set(normalize(text).split())
        hits = [h for h in sorted(folded, key=lambda e: -len(words & set(e.split())))[:n] if words & set(h.split())]
    return [folded[h] for h in hits]


def plan(text):
    """{'ok', 'scenario', 'items', 'reason', 'suggestions'}: a scenario or a pick of catalogue items, else refused."""
    t = normalize(text)
    if not t:
        return dict(ok=False, reason='Lệnh trống', suggestions=EXAMPLES[:3])
    m = SCENARIO_FORM.match(t)
    if m:
        name = next(n for a, n in SCEN_ALIASES if a == m.group('s'))
        return dict(ok=True, scenario=name, items=list(SCENARIOS[name]['items']), form='scenario')
    if PICK_FORM.match(t):
        body = re.sub(rf'^{PICK_LEAD}\s+', '', t)
        items = []
        for part in re.split(SEP, body):
            part = re.sub(rf'^{QTY}', '', part.strip())
            item = next((i for a, i in ITEM_ALIASES if a == part), None)
            if item and item not in items:
                items.append(item)
        if len(items) > MAX_ITEMS:
            return dict(ok=False, reason=f'Chưa hỗ trợ đơn quá {MAX_ITEMS} vật', suggestions=suggest(text))
        return dict(ok=True, scenario=None, items=items, form='pick')
    known = [ITEMS[i][0] for a, i in ITEM_ALIASES if re.search(rf'(?<!\w){re.escape(a)}(?!\w)', t)]
    reason = 'Chưa hỗ trợ lệnh này: chỉ nhận tên kịch bản (vd "bữa sáng") hoặc "lấy <tên vật> và <tên vật>"'
    if known:
        reason += f' (nhận ra: {", ".join(dict.fromkeys(known))}; phần còn lại không khớp mẫu)'
    return dict(ok=False, reason=reason, suggestions=suggest(text))


if __name__ != '__main__':  # imported by the planner test: no Isaac
    raise ImportError('shelf_task_session runs Isaac on import; test the planner with --selftest')

ap = argparse.ArgumentParser()
ap.add_argument('--selftest', action='store_true', help='check the planner patterns and exit (no Isaac)')
ap.add_argument('--headless', action='store_true')
ap.add_argument('--orders', default='', help="';'-separated orders to run, then exit (no console)")
ap.add_argument('--seed', type=int, default=0, help='stock layout seed at start')
ap.add_argument('--out', default='', help='event log (events.jsonl) and a camera snapshot after each command')
ap.add_argument('--scripts', default=os.environ.get('SHELF_SIM_SCRIPTS', ''),
                help='Training-Management-Server/scripts (shelf_local_sim.py); default $SHELF_SIM_SCRIPTS')
ap.add_argument('--executor', choices=['expert', 'policy'], default='expert')
ap.add_argument('--checkpoint', default='', help='policy: SmolVLA pretrained_model dir, served by policy_server.py')
ap.add_argument('--train-python', default=os.environ.get('TRAIN_PYTHON', ''), help='python with lerobot (policy_server.py)')
ap.add_argument('--port', type=int, default=5555, help='policy: policy_server.py port')
ap.add_argument('--agent-url', default='', help='policy: Robot-Agent-Monitor VLA API instead of a local checkpoint')
ap.add_argument('--agent-profile', default='')
ap.add_argument('--agent-version', default='')
ap.add_argument('--agent-namespace', default='franka_sim')
ap.add_argument('--skill-seconds', type=float, default=15.0, help='policy: time limit of the in-bin skill')
ap.add_argument('--models-root', default=os.environ.get('SHELF_MODELS_ROOT', ''),
                help='Training-Management-Server/outputs: the checkpoints of this task offered on the page '
                     '(default $SHELF_MODELS_ROOT, else <scripts>/../outputs)')
ap.add_argument('--results-root', default=os.environ.get('SHELF_RESULTS_ROOT', ''),
                help='results/shelfpicking_local_data: E01 scores shown next to each checkpoint '
                     '(default $SHELF_RESULTS_ROOT, else <models-root>/../results/shelfpicking_local_data)')
ap.add_argument('--render', choices=['on-demand', 'always'], default='on-demand',
                help='on-demand (default): render only the frames the live view and the policy use (15 fps), the rest '
                     'physics only; always: render every physics step (slower)')
ap.add_argument('--realtime', type=float, default=1.0,
                help='pace the robot to this many times real time so the live view moves smoothly (0: as fast as it can)')
ap.add_argument('--video-buffer', type=float, default=1.5,
                help='live view: seconds of frames kept ahead and played at a steady rate, so the pauses while the '
                     'policy infers do not show (0: show frames as they come)')
ap.add_argument('--http-port', type=int, default=0, help='control API port (0: off); the monitor page uses 8765')
ap.add_argument('--no-console', action='store_true', help='with --http-port: do not read orders from stdin')
A = ap.parse_args()

if A.selftest:
    cases = {'bữa sáng': True, 'Chuẩn bị bữa trưa nhé': True, 'làm ơn lấy lon súp và hộp đường': True,
             'lấy lon cà phê, hộp bánh quy rồi gạch xốp': True, 'pick the soup can and the sugar box': True,
             'robot ơi lấy 1 hộp pudding': True, 'lấy điện thoại': False, 'bữa tối': False,
             'lấy lon súp rồi đặt lên bàn': False, 'xin chào': False, 'lấy': False}
    bad = 0
    for text, want in cases.items():
        p = plan(text)
        bad += p['ok'] != want
        print(('OK  ' if p['ok'] == want else 'SAI ') + f'{text!r:45} -> ' +
              (f"{p.get('scenario') or 'lấy'}: {p['items']}" if p['ok'] else f"{p['reason']} | gợi ý {p['suggestions']}"))
    raise SystemExit(1 if bad else 0)

if not A.scripts:
    ap.error('--scripts or $SHELF_SIM_SCRIPTS: the Training-Management-Server/scripts folder')
if A.executor == 'policy' and not (A.checkpoint or A.agent_url):
    ap.error('--executor policy needs --checkpoint or --agent-url')
A.scripts = str(Path(A.scripts).resolve())
MODELS_ROOT = Path(A.models_root or Path(A.scripts).parent / 'outputs').resolve()
RESULTS_ROOT = Path(A.results_root or MODELS_ROOT.parent / 'results' / 'shelfpicking_local_data').resolve()

sys.path.insert(0, A.scripts)
os.chdir(A.scripts)
# shelf_local_sim parses its own argv and starts Isaac on import: gripper, policy mode (the mode only changes its own
# scoring loop; expert_grip runs in it too, so the page can switch between the expert and checkpoints)
sim_argv = ['--mode', 'policy', '--skill-seconds', str(A.skill_seconds), '--render', A.render] + (
    ['--agent-url', A.agent_url, '--agent-profile', A.agent_profile, '--agent-version', A.agent_version,
     '--agent-namespace', A.agent_namespace] if A.agent_url else ['--port', str(A.port)])
sys.argv = ['shelf_local_sim.py', '--tool', 'gripper'] + sim_argv + (['--headless'] if A.headless else [])
import numpy as np  # noqa: E402
import shelf_local_sim as S  # noqa: E402, N812

# copies (same model, own rigid body) so the shelf holds repeats: '<item>#2' for every item (the reserve behind it in
# its lane), '<item>#3' for the items the scenarios ask for most (the spare lanes). Added before the Sim is built (it
# creates one body per ITEMS entry); the sim's code is unchanged.
DEMAND = {}  # how often the scenarios ask for each item
for _sc in SCENARIOS.values():
    for _i in _sc['items']:
        DEMAND[_i] = DEMAND.get(_i, 0) + 1
N_LANES = 2 * sum((r, c) not in S.UNSERVED for r in range(S.ROWS) for c in range(S.COLS))
_BASE = list(S.ITEMS[:8])
_EXTRA = [n for n, *_ in sorted(_BASE, key=lambda it: (-DEMAND.get(it[0], 0), it[0]))][:max(0, N_LANES - len(_BASE))]
for _name, _shape, _size, _color, _mass in _BASE:
    for _copy in [f'{_name}#2'] + ([f'{_name}#3'] if _name in _EXTRA else []):
        S.ITEMS.append((_copy, _shape, _size, _color, _mass))
        if _name in S.YCB_MODEL:
            S.YCB_MODEL[_copy] = S.YCB_MODEL[_name]


def base(name):
    """'coffee can#2' -> 'coffee can'."""
    return name.split('#')[0]

# ------------------------------------------------------------------------------------------------ scene
SUITES = {  # suite -> (label, what varies); values as in shelf_local_sim.SUITE_VARY
    'E01': ('Chuẩn', 'Không nhiễu: ánh sáng, vị trí, khối lượng như lúc train'),
    'E02': ('Lệch vị trí', 'Vật lệch ngang trong ô (2–18 mm)'),
    'E04': ('Vật phía sau', 'Vật dự trữ hàng sau sát vật hàng trước (che nhiều hơn, như lúc train E04)'),
    'E07': ('Ánh sáng', 'Cường độ ×0.5–×2, nhiệt màu 3000–7500 K'),
    'E08': ('Vật lý', 'Khối lượng ×0.5–×2, ma sát 0.3–0.9'),
    'C1': ('Lệch + phía sau', 'E02 và E04 cùng lúc'),
    'C2': ('Ánh sáng + phía sau', 'E07 và E04 cùng lúc'),
}
LEVELS = {'dev': 'Vừa (10–90)', 'test': 'Khắc nghiệt (0–10 / 90–100)'}
PRESETS = {'layout-1': ('Kệ 1', 0), 'layout-2': ('Kệ 2', 1), 'layout-3': ('Kệ 3', 2), 'random': ('Ngẫu nhiên', None)}
DEMOS = {  # one click: scene + order
    'breakfast': dict(label='Bữa sáng · cảnh chuẩn', preset='layout-1', suite='E01', level='dev', order='bữa sáng'),
    'lunch-light': dict(label='Bữa trưa · ánh sáng lạ', preset='layout-2', suite='E07', level='dev', order='bữa trưa'),
    'coffee-jitter': dict(label='Pha cà phê · vật lệch', preset='layout-3', suite='E02', level='dev', order='pha cà phê'),
    'dessert-physics': dict(label='Tráng miệng · vật lý khác', preset='layout-1', suite='E08', level='test',
                            order='tráng miệng'),
    'pick-two-behind': dict(label='Lấy 2 vật · có vật phía sau', preset='layout-2', suite='E04', level='dev',
                            order='lấy lon súp và hộp đường'),
}
SUITE_IDS = [s for s in SUITES if s in S.SUITE_VARY]


def label(item):
    return ITEMS.get(base(item), (item,))[0]



# ------------------------------------------------------------------------------------------------ executors
# the checkpoints of this task: SmolVLA trained on a shelf_local dataset, with this sim's inputs and outputs
TASK_INPUTS = {'observation.state': [8], 'observation.images.front': [3, 240, 320],
               'observation.images.wrist': [3, 240, 320]}
TASK_ACTION = [8]  # 7 arm joints + gripper


def ckpt_id(path):
    p = Path(path).parts
    return f'{p[-4]}/{p[-2]}' if len(p) >= 4 and p[-3] == 'checkpoints' else Path(path).name


def e01_score(run, step):
    """The latest screening of this checkpoint with at least 10 E01 trials: (placed, trials)."""
    files = sorted(RESULTS_ROOT.glob(f'v*/dev/{run}_{step}/runs/*-screening.jsonl'), key=lambda f: f.name, reverse=True)
    for f in files:
        try:
            rows = [json.loads(line) for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
        except (OSError, ValueError):
            continue
        e01 = [r for r in rows if r.get('suite') == 'E01']
        if len(e01) >= 10:
            return dict(ok=sum(bool(r.get('success')) for r in e01), n=len(e01), run_id=f.name.split('.')[0])
    return None


def task_checkpoints():
    """Checkpoints under MODELS_ROOT that can run this task (not step 0: a grounding-only checkpoint has no trained
    actor). Best E01 first."""
    out = []
    for ck in sorted(MODELS_ROOT.glob('*/checkpoints/*/pretrained_model')):
        step, run = ck.parent.name, ck.parent.parent.parent.name
        if not step.isdigit() or int(step) == 0:
            continue
        try:
            cfg = json.loads((ck / 'config.json').read_text(encoding='utf-8'))
            tc = json.loads((ck / 'train_config.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        dataset = str((tc.get('dataset') or {}).get('repo_id', '')).split('/')[-1]
        inputs = {k: v.get('shape') for k, v in (cfg.get('input_features') or {}).items()}
        action = ((cfg.get('output_features') or {}).get('action') or {}).get('shape')
        if cfg.get('type') != 'smolvla' or not dataset.startswith('shelf_local') or inputs != TASK_INPUTS \
                or action != TASK_ACTION:
            continue
        out.append(dict(id=f'{run}/{step}', run=run, step=step, dataset=dataset, e01=e01_score(run, step), path=str(ck)))
    def rate(m):
        return m['e01']['ok'] / m['e01']['n'] if m['e01'] else -1
    return sorted(out, key=lambda m: (-rate(m), m['id']))


EXEC = dict(kind=A.executor, checkpoint=A.checkpoint)  # what runs the in-bin skill now; switched from the page


def executor_info():
    if EXEC['kind'] == 'expert':
        return dict(kind='expert', id='expert', label='Expert (kịch bản có sẵn, tham chiếu)')
    if A.agent_url:
        return dict(kind='policy', id='robot-agent', source='robot-agent',
                    label=f'SmolVLA trên Robot-Agent-Monitor ({A.agent_profile}/{A.agent_version})')
    name = ckpt_id(EXEC['checkpoint'])
    return dict(kind='policy', id=name, label=f'SmolVLA {name}', source='checkpoint', checkpoint=name)


# ------------------------------------------------------------------------------------------------ shared state
class Hub:
    """What the HTTP thread reads and the sim thread writes: events, state, camera frames."""

    def __init__(self):
        self.lock = threading.Condition()
        self.events, self.seq = [], 0
        self.state = dict(busy=False, phase='', loading=None, scene=None, stock=[], tote=[], order=None, history=[],
                          executor=executor_info(), cancel=False, ready=False)
        self.frame = (0, None, None)  # seq, front, wrist (RGB arrays): what the live view shows
        self.buf = collections.deque()  # (made at, front, wrist): frames from the sim not shown yet
        self.playing = False  # the player thread runs (with the control API): frames go through the buffer
        self.delay = 0.0
        self.jpeg = {}  # name -> (frame seq, bytes)
        self.log = None

    def emit(self, kind, msg, **data):
        print(f"[{time.time() - T0:7.1f}s] {kind:7s} {msg}", flush=True)
        with self.lock:
            self.seq += 1
            ev = {'seq': self.seq, 't': round(time.time() - T0, 2), 'kind': kind, 'msg': msg, **data}
            self.events.append(ev)
            del self.events[:-500]
            self.lock.notify_all()
        if self.log is not None:
            self.log.write(json.dumps(ev, ensure_ascii=False, default=str) + '\n')
            self.log.flush()

    def update(self, **kw):
        with self.lock:
            self.state.update(json.loads(json.dumps(kw, default=str)))
            self.lock.notify_all()

    def snapshot(self):
        with self.lock:
            out = json.loads(json.dumps(self.state, default=str))
            out['video_delay'] = round(self.delay, 2)  # how far the live view is behind the sim (the page delays phases)
            out['session'] = round(T0, 3)  # changes when the session restarts: the page reopens its camera streams
            return out

    def wait_events(self, after, timeout):
        end = time.time() + timeout
        with self.lock:
            while not any(e['seq'] > after for e in self.events) and time.time() < end:
                self.lock.wait(max(0.0, end - time.time()))
            return json.loads(json.dumps([e for e in self.events if e['seq'] > after], default=str)), self.seq

    def set_frame(self, front, wrist, flush=False):
        """A new frame from the sim. Buffered and played by `play` at a steady rate; flush: show it now, drop the rest
        (a new scene)."""
        with self.lock:
            if flush or not self.playing:
                self.buf.clear()
                self.frame = (self.frame[0] + 1, front, wrist)
                self.delay = 0.0
                self.lock.notify_all()
            else:
                self.buf.append((time.time(), front, wrist))
                while len(self.buf) > 4 * STREAM_FPS:  # at most 4 s (~110 MB): drop the oldest
                    self.buf.popleft()

    def clear_frames(self):
        with self.lock:
            self.buf.clear()

    def play(self):
        """Live view player: one buffered frame per 1/STREAM_FPS s, slower (down to x0.3) when the buffer runs low and
        faster (up to x1.5) when it grows. The sim runs at ~x0.5 real time while the policy infers (it waits for each
        chunk), at x1 otherwise: the picture slows down smoothly there instead of freezing."""
        target = max(1.0, A.video_buffer * STREAM_FPS)
        started, nxt = False, time.time()
        self.playing = True
        while True:
            with self.lock:
                n = len(self.buf)
            if n == 0 or (not started and n < target / 2):  # ran dry (a long pause): refill half before playing on
                started = False
                time.sleep(0.005)
                nxt = time.time()
                continue
            started = True
            with self.lock:
                t_made, front, wrist = self.buf.popleft()
                self.frame = (self.frame[0] + 1, front, wrist)
                self.delay = time.time() - t_made
                self.lock.notify_all()
            rate = min(1.5, max(0.3, n / target))
            nxt += 1.0 / (STREAM_FPS * rate)
            wait = nxt - time.time()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:
                nxt = time.time()

    def wait_frame(self, after, timeout):
        end = time.time() + timeout
        with self.lock:
            while self.frame[0] <= after and time.time() < end:
                self.lock.wait(max(0.0, end - time.time()))
            return self.frame[0]

    def camera_jpeg(self, name):
        with self.lock:
            seq, front, wrist = self.frame
            cached = self.jpeg.get(name)
        if cached and cached[0] == seq:
            return cached[1]
        img = front if name == 'front' else wrist
        if img is None:
            return None
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='JPEG', quality=78)
        data = buf.getvalue()
        with self.lock:
            self.jpeg[name] = (seq, data)
        return data


T0 = time.time()
FRAME_EVERY = 4  # physics steps between camera frames (60 Hz physics): 15 fps live view
STREAM_FPS = 15
HUB = Hub()
emit = HUB.emit
JOBS = queue.Queue()
N_ORDER = [0]


# ------------------------------------------------------------------------------------------------ cell
class Cell:
    def __init__(self, seed):
        self.sim = sim = S.Sim()
        sim.dart_gen, sim.regrasp_rng = None, None
        sim.skill_t0, sim.handover_t, sim.infer_ms = None, None, []
        self.inv = {}  # copy -> {bin (row, col) 0-based, lane, slot front|behind, state in_stock|picked|wrong_pick|lost}
        self.n_snap = 0
        self.sock, self.server = None, None
        self.scene = None
        self.hide_frames = False  # while the shelf is rebuilt: the page shows "loading", not items flying around
        if EXEC['kind'] == 'policy':
            self.connect()
        last = [None]
        step = sim.step
        pace = [time.time(), 0]  # wall clock anchor, physics steps since

        def step_with_phase(render=False):  # stream the phases (BT / skill / carry / release) and camera frames
            if sim.phase and sim.phase != last[0]:
                last[0] = sim.phase
                HUB.update(phase=sim.phase)
                emit('phase', sim.phase)
            live = not self.hide_frames
            # on-demand rendering: render the step before each live-view frame (the policy renders its own)
            step(render or (live and sim.t % FRAME_EVERY == FRAME_EVERY - 1))
            if live and sim.t % FRAME_EVERY == 0:
                self.frame()
            if live and A.realtime > 0:  # no faster than real time; after a stall (inference) start again from now
                pace[1] += 1
                ahead = pace[0] + pace[1] / (S.PHYSICS_HZ * A.realtime) - time.time()
                if ahead > 0:
                    time.sleep(ahead)
                elif ahead < -0.2:
                    pace[0], pace[1] = time.time(), 0
        sim.step = step_with_phase
        self.build('layout-1' if seed == 0 else 'random', 'E01', 'dev', seed=seed)

    def loading(self, kind, msg):
        HUB.update(loading=dict(kind=kind, msg=msg))
        emit('loading', msg, loading=kind)

    def frame(self, flush=False):
        front, wrist = self.sim.grab()
        HUB.set_frame(front, wrist, flush)

    def connect(self):
        """The policy executor: the robot-agent bundle (ROS) or a local policy_server.py on the checkpoint."""
        if A.agent_url:
            from jetson_eval_transport import JetsonAgent
            self.sock = JetsonAgent(A.agent_url, A.agent_profile, A.agent_version, S.JOINT_NAMES, ['front', 'wrist'],
                                    namespace=A.agent_namespace)
            emit('policy', f'executor: Robot-Agent-Monitor {A.agent_url} bundle {A.agent_profile}/{A.agent_version}')
            return
        import socket
        import subprocess
        if not A.train_python:
            raise SystemExit('--train-python or $TRAIN_PYTHON: the python with lerobot, for policy_server.py')
        emit('policy', f'nạp {executor_info()["checkpoint"]} (policy_server.py, cổng {A.port})')
        self.server = subprocess.Popen([A.train_python, '-u', 'policy_server.py', '--checkpoint', EXEC['checkpoint'],
                                        '--port', str(A.port)], cwd=A.scripts)
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection((S.HOST, A.port), timeout=300)
                break
            except OSError:
                if self.server.poll() is not None or time.time() - t0 > 300:
                    self.stop_server()
                    raise RuntimeError('policy_server.py did not start (see the session output)')
                time.sleep(2)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        S.send_msg(self.sock, {'cmd': 'info'})
        info = S.recv_msg(self.sock)
        emit('policy', f'executor: SmolVLA {executor_info()["checkpoint"]} ({info.get("policy_type")}, '
                       f'{info.get("n_action_steps")} actions per chunk)', info=info)

    def stop_server(self):
        if self.sock is not None and not A.agent_url:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        if self.server is not None:
            self.server.terminate()
            try:
                self.server.wait(30)
            except Exception:
                self.server.kill()
        self.server = None

    def close(self):
        self.stop_server()

    def set_executor(self, mid):
        """Switch what runs the in-bin skill: 'expert' or a checkpoint id of task_checkpoints() (run/step)."""
        if A.agent_url:
            raise ValueError('executor is the Robot-Agent-Monitor bundle (--agent-url): not switchable')
        if mid == 'expert':
            self.stop_server()
            EXEC.update(kind='expert', checkpoint='')
        else:
            m = next((m for m in task_checkpoints() if m['id'] == mid), None)
            if m is None:
                raise ValueError(f'checkpoint {mid} is not a checkpoint of this task')
            old = dict(EXEC)
            self.stop_server()
            EXEC.update(kind='policy', checkpoint=m['path'])
            HUB.update(executor=dict(executor_info(), loading=True))
            self.loading('model', f'Đang nạp model {mid}… (khoảng 1 phút)')
            try:
                self.connect()
            except Exception:
                EXEC.update(kind='expert', checkpoint='')  # the previous server is gone: fall back to the expert
                HUB.update(executor=executor_info())
                emit('error', f'không nạp được {mid}; chuyển về expert (trước đó: {old["kind"]})')
                raise
        HUB.update(executor=executor_info(), loading=None)
        emit('executor', f'executor: {executor_info()["label"]}', executor=executor_info())

    # ---------------------------------------------------------------- scene and stock
    def build(self, preset, suite, level, seed=None):
        """Restock the shelf: a layout (preset seed or random) with the suite's noise. Every lane of the served bins
        gets an item at the front (at the lip, as the training layouts), items repeat across bins (copies) so an
        order can be picked again without a reset; no bin holds two of the same item (the command names the item and
        the bin). With 'behind' noise some lanes get a second item behind the front one (occluded: not pickable).
        A flow rack: each lane holds one item, at the lip, with its copy as the reserve behind it (when the front one is
        taken the reserve slides to the lip, see `slide`); the spare lanes get a third copy of the items asked for
        most. With the suite's 'behind' value the reserve stands right behind the front item (tight, as in E04), else
        3 cm back. The stock record (self.inv) follows every pick
        until the next build."""
        if preset not in PRESETS or suite not in SUITE_IDS or level not in LEVELS:
            raise ValueError('scene: unknown preset / suite / level')
        if seed is None:
            seed = PRESETS[preset][1]
        if seed is None:
            seed = int(time.time() * 1000) % 100000
        self.loading('scene', f'Đang dựng cảnh {PRESETS[preset][0]} · {suite} {SUITES[suite][0]}…')
        self.hide_frames = True
        HUB.clear_frames()
        sim, rng = self.sim, np.random.default_rng(seed)
        scope = S.suite_scope(suite, level, np.random.default_rng([seed, 11]))
        jitter = scope.get('spatial_jitter')  # None: nominal (the session's tight 1 cm)
        behind = scope.get('spatial_behind')
        sim.apply_scope({'visual': scope['visual'], 'spatial': S.NOMINAL, 'geometry': None, 'physical': scope['physical']})
        sim.suction_off()
        sim.set_arm(S.HOME)
        for k, name in enumerate(sim.items):
            sim.park(name, k)
        served = [(r, c) for r in range(S.ROWS) for c in range(S.COLS) if (r, c) not in S.UNSERVED]
        bins = [served[i] for i in rng.permutation(len(served))]
        lane_w = (S.BIN_W - S.BOARD) / 2
        def fits(n):
            return sim.items[n]['dims'][1] <= lane_w - 0.01 and sim.items[n]['dims'][2] <= S.BIN_H - S.BOARD - 0.02
        # lateral jitter: nominal 0.2-1.0 cm (tight, as the session always had); the suite's value as the training layouts
        jit_m = 0.002 + 0.008 if jitter is None else 0.002 + 0.016 * jitter / 100.0
        gap = 0.01 if behind is not None else 0.03  # the reserve behind the front item
        lanes = [(b, lane) for b in bins for lane in range(2)]
        # a lane per item (flow rack: the item at the lip, its copy #2 behind); the spare lanes: copies #3 at the lip
        plan_lanes = [[str(n), f'{n}#2'] for n in rng.permutation([n for n in sim.items if '#' not in n]) if fits(n)]
        plan_lanes += [[n] for n in sorted((n for n in sim.items if n.endswith('#3') and fits(n)),
                                           key=lambda n: (-DEMAND.get(base(n), 0), n))]
        self.inv = {}
        free = list(lanes)
        for names in plan_lanes:  # no bin holds two lanes of the same item (the command names item and bin)
            spot = next(((rc, lane) for rc, lane in free
                         if base(names[0]) not in {base(n) for n, e in self.inv.items() if e['bin'] == rc}), None)
            if spot is None:
                continue
            free.remove(spot)
            (r, c), lane = spot
            o = S.bin_origin(r, c)
            y_c = o[1] - lane_w * (lane + 0.5)
            depth = 0.0
            for row, name in enumerate(names):
                d = sim.items[name]['dims']
                x = o[0] + 0.012 + depth + rng.uniform(0.0, 0.006) + d[0] / 2
                if x + d[0] / 2 > o[0] + S.BIN_D - 0.01:
                    break
                slack = max(0.0, (lane_w - d[1]) / 2 - 0.005)
                y = y_c + rng.uniform(-1, 1) * min(slack, jit_m)
                z = o[2] + d[2] / 2 + 0.002
                sim.items[name]['rigid'].set_world_poses(positions=np.array([[x, y, z]]),
                                                         orientations=np.array([[1.0, 0, 0, 0]]))
                sim.items[name]['rigid'].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
                self.inv[name] = dict(bin=(r, c), lane=lane, slot='front' if row == 0 else 'behind', state='in_stock')
                depth += d[0] + gap
        sim.settle(0.6)
        for _ in range(3):  # fresh frames of the new shelf (rendered frames lag a step or two)
            sim.step(render=True)
        self.hide_frames = False
        self.frame(flush=True)
        HUB.update(loading=None)
        self.scene = dict(preset=preset, preset_label=PRESETS[preset][0], seed=seed, suite=suite,
                          suite_label=SUITES[suite][0], level=level, level_label=LEVELS[level],
                          values={k: v for k, v in scope.items() if k in ('visual', 'physical', 'spatial_jitter',
                                                                          'spatial_behind') and v is not None})
        self.publish()
        emit('scene', f'dựng cảnh {PRESETS[preset][0]} (seed {seed}), nhiễu {suite} {SUITES[suite][0]}, mức {LEVELS[level]}: '
             + self.stock_text(), scene=self.scene)
        emit('stock', 'kho: ' + self.inventory_text(), inventory=self.inventory())

    def inventory(self):
        """item -> [[row, column, lane, picked], ...] (1-based bins, lane 0/1), plus where each copy is now."""
        out = {}
        for n, e in sorted(self.inv.items(), key=lambda x: (base(x[0]), x[1]['bin'], x[1]['lane'])):
            out.setdefault(base(n), []).append(dict(
                copy=n, bin=[e['bin'][0] + 1, e['bin'][1] + 1], lane=e['lane'], slot=e['slot'], state=e['state'],
                picked=e['state'] in ('picked', 'wrong_pick'),
                row=[e['bin'][0] + 1, e['bin'][1] + 1, e['lane'], e['state'] in ('picked', 'wrong_pick')]))
        return out

    def inventory_text(self):
        return '; '.join(f'{b}: ' + ', '.join(f'({r}, {c}, {lane}, {picked})' for r, c, lane, picked in
                                               (x['row'] for x in v)) for b, v in self.inventory().items())

    def available(self, item):
        """Copies of a catalogue item the robot can pick now: front, still in stock, still in their bin."""
        return [n for n, e in self.inv.items() if base(n) == item and e['slot'] == 'front' and e['state'] == 'in_stock'
                and self.sim.in_bin(n, *e['bin'])]

    def out_of_stock(self):
        return [label(i) for i in ITEMS if not self.available(i)]

    def publish(self):
        inv = self.inventory()
        HUB.update(scene=self.scene, stock=self.stock_json(), inventory=inv, out_of_stock=self.out_of_stock(),
                   available={i: sum(1 for x in inv.get(i, []) if x['slot'] == 'front' and x['state'] == 'in_stock')
                              for i in ITEMS},
                   tote=[dict(item=n, label=label(n)) for n in self.sim.items if self.sim.in_tote(n)])

    def stock_json(self):
        rows = [dict(item=base(n), copy=n, label=label(n), bin=[e['bin'][0] + 1, e['bin'][1] + 1], slot=e['slot'])
                for n, e in self.inv.items() if e['state'] == 'in_stock']
        return sorted(rows, key=lambda x: (x['bin'], x['slot'] != 'front'))

    def stock_text(self):
        by_bin = {}
        for n, e in self.inv.items():
            if e['state'] == 'in_stock':
                by_bin.setdefault(e['bin'], []).append(base(n) + (' (phía sau)' if e['slot'] == 'behind' else ''))
        return '; '.join(f'ô hàng {r + 1} cột {c + 1}: {", ".join(v)}' for (r, c), v in sorted(by_bin.items()))

    def check(self, items):
        """The plan against the stock: a command per item that still has a pickable copy (the copy in the lowest
        bin), and the items it cannot have (out of stock / only behind another item)."""
        cmds, missing, used = [], [], set()
        for i in items:
            free = sorted((n for n in self.available(i) if n not in used), key=lambda n: self.inv[n]['bin'])
            if free:
                n = free[0]
                used.add(n)
                r, c = self.inv[n]['bin']
                cmds.append(dict(item=i, copy=n, label=label(i), bin=[r + 1, c + 1], status='pending',
                                 task=S.task_text(i, r, c), left=len(free) - 1))
            else:
                hidden = any(base(n) == i and e['slot'] == 'behind' and e['state'] == 'in_stock'
                             for n, e in self.inv.items())
                missing.append(dict(item=i, label=label(i),
                                    reason='chỉ còn ở hàng sau (bị che)' if hidden else 'hết hàng trên kệ'))
        return cmds, missing

    def slide(self):
        """Flow rack: a lane whose front copy is gone (picked, carried by mistake, knocked out) gets its reserve slid
        to the lip."""
        sim, lane_w = self.sim, (S.BIN_W - S.BOARD) / 2
        for n, e in list(self.inv.items()):
            if e['slot'] != 'behind' or e['state'] != 'in_stock':
                continue
            if any(x['slot'] == 'front' and x['state'] == 'in_stock' and x['bin'] == e['bin'] and x['lane'] == e['lane']
                   for x in self.inv.values()):
                continue
            (r, c), d = e['bin'], sim.items[n]['dims']
            o = S.bin_origin(r, c)
            p = sim.pos(n)
            x = o[0] + 0.012 + 0.003 + d[0] / 2
            y = p[1] if abs(p[1] - (o[1] - lane_w * (e['lane'] + 0.5))) < lane_w / 2 else o[1] - lane_w * (e['lane'] + 0.5)
            sim.items[n]['rigid'].set_world_poses(positions=np.array([[x, y, o[2] + d[2] / 2 + 0.002]]),
                                                  orientations=np.array([[1.0, 0, 0, 0]]))
            sim.items[n]['rigid'].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
            e['slot'] = 'front'
            emit('restock', f'kệ trượt: {base(n)} lên mép ô hàng {r + 1} cột {c + 1}', copy=n, bin=[r + 1, c + 1])
        sim.settle(0.3)

    def in_bin(self, r, c):
        return {n: self.sim.pos(n) for n, e in self.inv.items()
                if e['bin'] == (r, c) and e['state'] == 'in_stock' and self.sim.in_bin(n, r, c)}

    # ---------------------------------------------------------------- orders
    def pick(self, cmd, k, n):
        sim, item, copy = self.sim, cmd['item'], cmd['copy']
        e = self.inv[copy]
        r, c = e['bin']
        task = S.task_text(item, r, c)
        placed = self.in_bin(r, c)
        if copy not in placed:
            e['state'] = 'lost'
            return dict(status='skipped', reason=f'không còn nằm trong ô hàng {r + 1} cột {c + 1}')
        emit('cmd', f'lệnh {k}/{n}: "{task}"', item=item, copy=copy, bin=[r + 1, c + 1], task=task)
        t0 = time.time()
        sim.t, sim.tool_cmd, sim.phase = 0, 0.0, ''
        before_tote = {m for m in sim.items if sim.in_tote(m)}
        if EXEC['kind'] == 'policy':
            try:
                stage, detail = S.policy_skill(sim, r, c, placed, self.sock, task, copy)
            finally:
                if A.agent_url:
                    self.sock.end()
        else:
            stage, detail, _ = S.expert_grip(sim, r, c, copy, placed)
        if stage != 'placed':  # refused / handoff: back to the start pose before the next command
            sim.release_tool()
            sim.tool_cmd = 0.0
            S.go_home(sim)
        ok = stage == 'placed' and sim.in_tote(copy)
        if ok:
            e['state'] = 'picked'
        elif stage == 'refused':  # the arm cannot reach / grip this copy where it stands: not pickable from here on
            e['state'] = 'unreachable'
        wrong = [m for m in sim.items if m != copy and sim.in_tote(m) and m not in before_tote]
        for m in wrong:  # the executor carried another item to the tote
            if m in self.inv:
                self.inv[m]['state'] = 'wrong_pick'
        moved = [m for m, x in self.inv.items() if x['state'] == 'in_stock' and not sim.in_bin(m, *x['bin'])]
        for m in moved:  # knocked out of its bin: no longer in stock
            self.inv[m]['state'] = 'lost'
        self.slide()
        secs = time.time() - t0
        reason = (detail or {}).get('reason') if not ok else None
        emit('result', f'lệnh {k}/{n}: {item} -> {"ĐÃ VÀO THÙNG" if ok else stage} ({secs:.0f}s, '
                       f'{sim.t / S.PHYSICS_HZ:.1f}s sim)' + (f'; lý do: {reason}' if reason else '')
                       + (f'; rơi khỏi ô: {", ".join(map(base, moved))}' if moved else '')
                       + (f'; GẮP NHẦM vào thùng: {", ".join(map(base, wrong))}' if wrong else ''),
             item=item, copy=copy, stage=stage, ok=ok, detail=detail, knocked_out=moved, wrong_item=wrong)
        self.snapshot(f'{k}-{item.replace(" ", "_")}')
        return dict(status='done' if ok else 'failed', stage=stage, reason=reason, seconds=round(secs, 1),
                    sim_seconds=round(sim.t / S.PHYSICS_HZ, 1), wrong_item=[label(m) for m in wrong],
                    knocked_out=[label(m) for m in moved])

    def snapshot(self, tag):
        self.frame()
        if not A.out:
            return
        from PIL import Image
        front, wrist = self.sim.grab()
        self.n_snap += 1
        Image.fromarray(np.concatenate([front, wrist], 1)).save(Path(A.out) / f'{self.n_snap:02d}_{tag}.jpg')

    def order(self, text, oid):
        """Plan against what is left on the shelf (no reset between orders): the commands are the items still in
        stock; items out of stock are reported, and an order with nothing left is refused with a restock hint."""
        p = plan(text)
        if not p['ok']:
            emit('reject', f'"{text}": {p["reason"]}', suggestions=p['suggestions'])
            return
        cmds, missing = self.check(p['items'])
        miss = '; '.join(f'{m["label"]}: {m["reason"]}' for m in missing)
        if not cmds:
            emit('reject', f'"{text}": không còn vật nào trên kệ ({miss}). Đề xuất dựng lại cảnh.', missing=missing)
            HUB.update(order=dict(id=oid, text=text, scenario=p['scenario'], status='done', commands=[], placed=0,
                                  missing=missing))
            return
        o = dict(id=oid, text=text, scenario=p['scenario'], status='running', commands=cmds, missing=missing,
                 started=time.time())
        HUB.update(order=o, cancel=False)
        emit('plan', (f'kịch bản "{p["scenario"]}" = ' if p['scenario'] else 'lấy ') + ' + '.join(c['item'] for c in cmds)
             + (f' (bỏ: {miss})' if missing else ''), order=text, scenario=p['scenario'], commands=cmds, missing=missing)
        for k, c in enumerate(cmds, 1):
            if HUB.snapshot()['cancel']:
                c.update(status='skipped', reason='người vận hành dừng đơn')
                HUB.update(order=o)
                continue
            c['status'] = 'running'
            HUB.update(order=o)
            res = self.pick(c, k, len(cmds))
            while res.get('stage') == 'refused':  # this copy is out of reach: the next copy of the item, if any
                used = {x['copy'] for x in cmds}
                alt = sorted((n for n in self.available(c['item']) if n not in used), key=lambda n: self.inv[n]['bin'])
                if not alt:
                    break
                r, cc = self.inv[alt[0]]['bin']
                emit('retry', f'{c["label"]}: bản ở ô {c["bin"][0]}-{c["bin"][1]} tay không với tới, gắp bản ở ô '
                              f'{r + 1}-{cc + 1}', copy=alt[0])
                c.update(copy=alt[0], bin=[r + 1, cc + 1], task=S.task_text(c['item'], r, cc), status='running')
                HUB.update(order=o)
                res = self.pick(c, k, len(cmds))
            c.update(res)
            HUB.update(order=o, phase='')
            self.publish()
        ok = sum(c['status'] == 'done' for c in cmds)
        o.update(status='done', placed=ok, finished=time.time())
        hist = (HUB.snapshot()['history'] + [dict(id=oid, text=text, placed=ok, n=len(cmds))])[-10:]
        HUB.update(order=o, history=hist, phase='')
        emit('done', f'"{text}": {ok}/{len(cmds)} vật vào thùng; robot ở tư thế ban đầu',
             results={c['copy']: c['status'] for c in cmds})
        emit('stock', 'kho: ' + self.inventory_text(), inventory=self.inventory())
        empty = self.out_of_stock()
        if empty:
            emit('stock_low', f'Hết trên kệ: {", ".join(empty)}. Đề xuất dựng lại cảnh để nhập lại hàng.', items=empty)

# ------------------------------------------------------------------------------------------------ control API
def submit(kind, **kw):
    """Queue a job for the sim thread; refuse while the robot is busy."""
    with HUB.lock:
        if HUB.state['busy'] or not HUB.state['ready']:
            return False
        HUB.state['busy'] = True
        HUB.lock.notify_all()
    JOBS.put((kind, kw))
    return True


def stock_check(p):
    """A planned order against what is left on the shelf (the state the sim thread publishes): drop the items out of
    stock with a warning; nothing left -> refused, suggest a restock (rebuild the scene)."""
    avail = HUB.snapshot().get('available')
    if not p['ok'] or avail is None:
        return p
    have = [i for i in p['items'] if avail.get(i, 0) > 0]
    missing = [label(i) for i in p['items'] if avail.get(i, 0) == 0]
    p = dict(p, items=have, missing=missing, left={i: avail.get(i, 0) for i in p['items']})
    if not have:
        p.update(ok=False, restock=True, suggestions=[],
                 reason=f'Hết hàng trên kệ: {", ".join(missing)}. Đề xuất dựng lại cảnh để nhập lại hàng.')
    elif missing:
        p['warning'] = f'Hết {", ".join(missing)}: bỏ khỏi kế hoạch. Đề xuất dựng lại cảnh để nhập lại hàng.'
    return p


def catalog():
    return dict(
        scenarios=[dict(name=n, items=sc['items'], labels=[label(i) for i in sc['items']], aliases=sc['alias'])
                   for n, sc in SCENARIOS.items()],
        items=[dict(item=i, label=lab, aliases=al) for i, (lab, al) in ITEMS.items()],
        suites=[dict(id=s, label=SUITES[s][0], description=SUITES[s][1]) for s in SUITE_IDS],
        levels=[dict(id=k, label=v) for k, v in LEVELS.items()],
        presets=[dict(id=k, label=v[0], seed=v[1]) for k, v in PRESETS.items()],
        demos=[dict(id=k, **v) for k, v in DEMOS.items()],
        examples=EXAMPLES, max_items=MAX_ITEMS,
        shelf=dict(rows=S.ROWS, cols=S.COLS, unserved=sorted([r + 1, c + 1] for r, c in S.UNSERVED)),
        forms=['<kịch bản>, vd "bữa sáng", "chuẩn bị bữa trưa"',
               f'lấy <vật> [và | , | rồi] <vật>, vd "lấy lon súp và hộp đường" (tối đa {MAX_ITEMS} vật)'],
    )


class Api(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json; charset=utf-8'):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        try:
            return json.loads(self.rfile.read(n) or b'{}') if n else {}
        except ValueError:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == '/api/state':
            return self.send(200, HUB.snapshot())
        if u.path == '/api/catalog':
            return self.send(200, catalog())
        if u.path == '/api/models':
            models = [] if A.agent_url else [{k: v for k, v in m.items() if k != 'path'} for m in task_checkpoints()]
            return self.send(200, dict(current=executor_info()['id'], switchable=not A.agent_url,
                                       models=[dict(id='expert', label='Expert (tham chiếu)')] + models))
        if u.path == '/api/events':
            q = parse_qs(u.query)
            after = int((q.get('after') or ['0'])[0])
            wait = min(20.0, float((q.get('wait') or ['20'])[0]))
            ev, last = HUB.wait_events(after, wait)
            return self.send(200, dict(events=ev, last=last))
        m = re.fullmatch(r'/api/camera/(front|wrist)\.mjpg', u.path)
        if m:
            return self.stream(m.group(1))
        m = re.fullmatch(r'/api/camera/(front|wrist)\.jpg', u.path)
        if m:
            data = HUB.camera_jpeg(m.group(1))
            return self.send(200, data, 'image/jpeg') if data else self.send(404, dict(error='no frame yet'))
        return self.send(404, dict(error='not found'))

    def stream(self, name):
        """MJPEG: one connection, a new JPEG whenever the sim has a new frame (at most STREAM_FPS)."""
        self.close_connection = True
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        last = -1
        try:
            while True:
                t0 = time.time()
                seq = HUB.wait_frame(last, 5.0)
                data = HUB.camera_jpeg(name)
                if data is None:
                    continue
                last = seq
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                 + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                self.wfile.flush()
                time.sleep(max(0.0, 1.0 / STREAM_FPS - (time.time() - t0)))
        except OSError:  # the page closed the stream
            pass

    def do_POST(self):
        u = urlparse(self.path)
        b = self.body()
        if u.path == '/api/plan':
            p = stock_check(plan(str(b.get('text', ''))))
            return self.send(200 if p['ok'] else 422, p)
        if u.path == '/api/orders':
            text = str(b.get('text', '')).strip()
            p = stock_check(plan(text))
            if not p['ok']:
                return self.send(422, p)
            N_ORDER[0] += 1
            if not submit('order', text=text, oid=N_ORDER[0]):
                return self.send(409, dict(error='Robot đang bận: chờ đơn hiện tại xong'))
            return self.send(202, dict(accepted=True, id=N_ORDER[0], **p))
        if u.path == '/api/scene':
            preset, suite, level = b.get('preset', 'layout-1'), b.get('suite', 'E01'), b.get('level', 'dev')
            if preset not in PRESETS or suite not in SUITE_IDS or level not in LEVELS:
                return self.send(400, dict(error='preset / suite / level không hợp lệ'))
            if not submit('scene', preset=preset, suite=suite, level=level):
                return self.send(409, dict(error='Robot đang bận'))
            return self.send(202, dict(accepted=True))
        if u.path == '/api/demo':
            d = DEMOS.get(b.get('id'))
            if not d:
                return self.send(400, dict(error='demo không có'))
            N_ORDER[0] += 1
            if not submit('demo', oid=N_ORDER[0], **d):
                return self.send(409, dict(error='Robot đang bận'))
            return self.send(202, dict(accepted=True, id=N_ORDER[0]))
        if u.path == '/api/executor':
            mid = str(b.get('id', ''))
            if A.agent_url:
                return self.send(400, dict(error='Executor là bundle trên Robot-Agent-Monitor: không đổi được'))
            if mid != 'expert' and mid not in {m['id'] for m in task_checkpoints()}:
                return self.send(400, dict(error=f'{mid} không phải checkpoint của task này'))
            if not submit('executor', id=mid):
                return self.send(409, dict(error='Robot đang bận'))
            return self.send(202, dict(accepted=True))
        if u.path == '/api/cancel':
            HUB.update(cancel=True)
            emit('cancel', 'dừng đơn sau lệnh đang chạy')
            return self.send(200, dict(ok=True))
        return self.send(404, dict(error='not found'))


def serve(port):
    srv = ThreadingHTTPServer(('127.0.0.1', port), Api)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    emit('http', f'control API on http://127.0.0.1:{port}/api/state')
    return srv


# ------------------------------------------------------------------------------------------------ main loop
def console(cell, line):
    t = fold(line)
    if not t:
        return True
    if t in ('thoat', 'quit', 'exit', 'q'):
        return False
    if t in ('kho', 'stock', 'ton kho'):
        emit('stock', cell.stock_text() or 'kho trống', stock=cell.stock_json())
    elif t in ('kich ban', 'plans', 'scenarios'):
        emit('plans', '; '.join(f'{k} = {" + ".join(v["items"])}' for k, v in SCENARIOS.items()))
    elif t.startswith('xep lai') or t.startswith('restock'):
        num = re.findall(r'\d+', t)
        cell.build('random', cell.scene['suite'], cell.scene['level'], seed=int(num[0]) if num else None)
    else:
        N_ORDER[0] += 1
        cell.order(line, N_ORDER[0])
    return True


def run_job(cell, kind, kw):
    try:
        if kind == 'scene':
            cell.build(kw['preset'], kw['suite'], kw['level'])
        elif kind == 'order':
            cell.order(kw['text'], kw['oid'])
        elif kind == 'executor':
            cell.set_executor(kw['id'])
        elif kind == 'demo':
            cell.build(kw['preset'], kw['suite'], kw['level'])
            cell.order(kw['order'], kw['oid'])
        elif kind == 'console':
            return console(cell, kw['line'])
    except Exception as ex:  # keep the session up: report and go on
        import traceback
        traceback.print_exc()
        emit('error', f'{kind}: {type(ex).__name__}: {ex}')
    finally:
        cell.hide_frames = False
        HUB.update(busy=False, phase='', loading=None)
    return True


def main():
    if A.out:
        Path(A.out).mkdir(parents=True, exist_ok=True)
        HUB.log = open(Path(A.out) / 'events.jsonl', 'a', encoding='utf-8')
    cell = Cell(A.seed)
    cell.snapshot('stock')
    if A.orders:
        for o in A.orders.split(';'):
            console(cell, o.strip())
    else:
        if A.http_port:
            serve(A.http_port)
            if A.video_buffer > 0:
                threading.Thread(target=HUB.play, daemon=True).start()
        if not (A.http_port and A.no_console):
            def read():
                for line in sys.stdin:
                    JOBS.put(('console', dict(line=line.strip())))
                if not A.http_port:
                    JOBS.put(('console', dict(line='quit')))
            threading.Thread(target=read, daemon=True).start()
        HUB.update(ready=True)
        emit('ready', 'sẵn sàng nhận đơn (vd "bữa sáng", "lấy lon súp và hộp đường")')
        running, last_frame = True, 0.0
        while running and S.simulation_app.is_running():
            try:
                kind, kw = JOBS.get_nowait()
            except queue.Empty:
                S.simulation_app.update()  # keep the window and the cameras live between orders
                if time.time() - last_frame > 1.0 / STREAM_FPS:
                    last_frame = time.time()
                    cell.frame()
                if A.headless:
                    time.sleep(0.02)
                continue
            if kind == 'console':
                HUB.update(busy=True)
            running = run_job(cell, kind, kw)
            if running:
                emit('ready', 'sẵn sàng nhận đơn tiếp')
    cell.close()
    cell.sim.tl.stop()
    S.simulation_app.close()


if __name__ == '__main__':
    main()

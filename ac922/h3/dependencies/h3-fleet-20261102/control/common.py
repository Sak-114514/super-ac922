"""Small shared file/RPC helpers for the local H3 fleet."""
import json
import os
import socket
import time
import uuid
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def rpc(path, request, timeout=5):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(path))
        conn.sendall((json.dumps(request) + '\n').encode())
        buf = b''
        while b'\n' not in buf and len(buf) < 1 << 20:
            part = conn.recv(65536)
            if not part:
                break
            buf += part
    if not buf:
        raise RuntimeError('service returned no response')
    return json.loads(buf.split(b'\n', 1)[0])


def completed(queue, task_id):
    for state in ('DONE', 'FAILED'):
        path = Path(queue) / state / (task_id + '.json')
        if path.is_file():
            result = read_json(path)
            if state == 'FAILED':
                raise RuntimeError(result.get('error') or result.get('error_class') or 'job failed')
            return result
    return None


def wait_completed(queue, task_id, timeout=7200):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = completed(queue, task_id)
        if result is not None:
            return result
        time.sleep(1)
    raise TimeoutError('job exceeded its configured deadline: ' + task_id)


def normalize_request(body, recipes):
    """Resolve one explicit recipe; never silently discard submitted settings."""
    allowed = {'profile', 'mode', 'tier', 'orientation', 'prompt', 'refs', 'steps',
               'seed', 'width', 'height', 'frames', 'fps', 'priority', 'dryrun', 'dispatch_mode'}
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise ValueError('unsupported settings: ' + ', '.join(unknown))
    profile = body.get('profile')
    if profile is None:
        profile = {('ref2v', '720p'): 'ref768', ('ref2v', '544p-5s'): 'ref544',
                   ('t2v', '720p'): 'fasth3-t2v'}.get((body.get('mode'), body.get('tier')))
    if profile not in recipes:
        raise ValueError('choose a supported profile: ' + ', '.join(recipes))
    recipe = recipes[profile]
    dryrun=body.get('dryrun',False)
    if type(dryrun) is not bool:raise ValueError('dryrun must be a boolean')
    dispatch=body.get('dispatch_mode','auto')
    if dispatch not in ('auto','resident'):
        raise ValueError('use auto or resident; this service chooses its execution backend by profile')
    if not recipe.get('enabled', True):
        raise ValueError(recipe.get('unavailable_reason', profile + ' is unavailable'))
    if body.get('mode') is not None and body['mode'] != recipe['mode']:
        raise ValueError('mode does not match the selected LoRA profile')
    if body.get('tier') is not None:
        expected = '544p-5s' if profile == 'ref544' else '720p'
        if body['tier'] != expected:
            raise ValueError('tier does not match the selected LoRA profile')
    prompt = body.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be a nonempty string')
    refs = body.get('refs', [])
    if not isinstance(refs, list) or not all(isinstance(p, str) for p in refs):
        raise ValueError('refs must be an ordered list of server image paths')
    if recipe['mode'] == 't2v' and refs:
        raise ValueError('this text-to-video LoRA does not accept reference images')
    if recipe['mode'] == 'ref2v' and not 1 <= len(refs) <= recipe['max_references']:
        raise ValueError('reference count is outside this profile limit')
    for path in refs:
        if not Path(path).is_file():
            raise ValueError('reference image is missing: ' + path)
    if ('width' in body) != ('height' in body):
        raise ValueError('specify width and height together')
    width, height = body.get('width', recipe['width']), body.get('height', recipe['height'])
    orientation = body.get('orientation', 'landscape')
    if orientation not in ('portrait', 'landscape'):
        raise ValueError('orientation must be portrait or landscape')
    if 'width' not in body and orientation == 'portrait':
        width, height = min(width, height), max(width, height)
    if 'width' in body and 'orientation' in body:
        if (orientation == 'portrait' and width > height) or (orientation == 'landscape' and width < height):
            raise ValueError('orientation conflicts with the explicit width/height')
    if any(type(v) is not int or v < 32 or v % 32 for v in (width, height)):
        raise ValueError('width and height must be positive multiples of32')
    if not recipe['min_pixels'] <= width * height <= recipe['max_pixels']:
        raise ValueError('pixel area does not match this LoRA resolution tier')
    steps, seed = body.get('steps', recipe['default_steps']), body.get('seed', 42)
    if type(steps) is not int or not 2 <= steps <= 32:
        raise ValueError('steps must be an integer in[2,32]')
    if not recipe.get('variable_steps', True) and steps != recipe['default_steps']:
        raise ValueError('this profile currently uses its trained schedule only')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('seed must be a nonnegative integer below2^63')
    if 'fixed_seed' in recipe and seed != recipe['fixed_seed']:
        raise ValueError('this profile currently supports seed ' + str(recipe['fixed_seed']))
    if recipe.get('supported_canvases') and [width, height] not in recipe['supported_canvases']:
        raise ValueError('this profile has not enabled the requested canvas yet')
    if (type(body.get('frames',124)) is not int or type(body.get('fps',24)) is not int
            or body.get('frames', 124) != 124 or body.get('fps', 24) != 24):
        raise ValueError('this initial service supports124 frames at24fps')
    priority = body.get('priority', 5)
    if type(priority) is not int or not 0 <= priority <= 9:
        raise ValueError('priority must be an integer in[0,9]')
    return {'profile': profile, 'mode': recipe['mode'], 'prompt': prompt, 'refs': refs,
            'width': width, 'height': height, 'steps': steps, 'seed': seed,
            'frames': 124, 'fps': 24, 'priority': priority,
            'dryrun':dryrun,'dispatch_mode':dispatch,
            'requested_steps': body.get('steps'), 'default_steps': recipe['default_steps']}

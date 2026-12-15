#!/usr/bin/env python3
"""在 K1 开发板上隔离执行单个评测单元，并记录耗时、内存与独立质量校验。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

GIB_KIB = 1024 * 1024
RSS_LIMIT_KIB = 12 * GIB_KIB
AVAILABLE_FLOOR_KIB = GIB_KIB
STARTUP_AVAILABLE_KIB = 8 * GIB_KIB
ACCESS_CODE = '739261'
CODE_SENTENCE = f'The access code for this session is {ACCESS_CODE}. Remember it exactly. '
FILLER = 'The archive holds reports about weather, shipping schedules and harbour maintenance. '
QUESTION = '\n\nQuestion: What is the access code for this session? Answer with the six digits only.\nAnswer:'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def mem_available_kib() -> int:
    for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    raise RuntimeError('MemAvailable is absent')


def proc_rss_and_hwm_kib(pid: int) -> tuple[int | None, int | None]:
    status_path = Path(f'/proc/{pid}/status')
    if not status_path.is_file():
        return None, None
    rss = None
    hwm = None
    for line in status_path.read_text(encoding='utf-8').splitlines():
        if line.startswith('VmRSS:'):
            rss = int(line.split()[1])
        elif line.startswith('VmHWM:'):
            hwm = int(line.split()[1])
    return rss, hwm


def verify_loaded_cpu_lib(pid: int, expected_lib: Path, expected_sha256: str) -> tuple[bool, str]:
    maps_path = Path(f'/proc/{pid}/maps')
    if not maps_path.is_file():
        return False, 'maps_unavailable'
    resolved = str(expected_lib.resolve())
    matched_paths: set[str] = set()
    for line in maps_path.read_text(encoding='utf-8', errors='replace').splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6 and 'libggml-cpu.so' in parts[5]:
            matched_paths.add(parts[5].strip())
    if resolved not in matched_paths:
        return False, f'libggml_cpu_path_mismatch: {sorted(matched_paths)}'
    actual_sha = sha256_file(expected_lib)
    if expected_sha256 and actual_sha != expected_sha256:
        return False, f'libggml_cpu_sha256_mismatch: {actual_sha}'
    return True, resolved


def post_json(url: str, payload: dict, timeout_s: float) -> dict:
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=body,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode('utf-8'))


def post_stream_completion(url: str, payload: dict, timeout_s: float) -> dict:
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=body,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t_start = time.monotonic()
    t_first_token = None
    chunks: list[str] = []
    last_obj: dict = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            data_str = line[5:].strip()
            if data_str == '[DONE]':
                break
            obj = json.loads(data_str)
            last_obj = obj
            piece = obj.get('content', '')
            if piece and t_first_token is None:
                t_first_token = time.monotonic()
            if piece:
                chunks.append(piece)
    t_end = time.monotonic()
    timings = last_obj.get('timings', {})
    return {
        'content': ''.join(chunks),
        'client_ttft_ms': None if t_first_token is None else (t_first_token - t_start) * 1000.0,
        'client_total_ms': (t_end - t_start) * 1000.0,
        'timings': timings,
        'tokens_predicted': last_obj.get('tokens_predicted', timings.get('predicted_n', 0)),
        'tokens_evaluated': last_obj.get('tokens_evaluated', timings.get('prompt_n', 0)),
    }


def wait_server_ready(proc: subprocess.Popen, url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'server_exited_early:{proc.returncode}')
        try:
            with urllib.request.urlopen(url + '/health', timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise TimeoutError('server_health_timeout')


def build_clean_env(binary_dir: Path, spert_lib_dir: Path, tcm_dir: Path, env_extra: dict[str, str]) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(('SPINE_', 'SPACEMIT_', 'GGML_', 'LLAMA_', 'OMP_', 'GOMP_', 'KMP_'))
        and k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT')
    }
    env['LD_LIBRARY_PATH'] = ':'.join(str(p.resolve()) for p in (binary_dir, tcm_dir, spert_lib_dir))
    env.update(env_extra)
    return env


def build_exact_prompt(url: str, target_tokens: int, timeout_s: float, chatml_nothink: bool = False) -> list[int]:
    if chatml_nothink:
        head_str = '<|im_start|>user\n' + CODE_SENTENCE
        tail_str = (
            '\n\nQuestion: What is the access code for this session? '
            'Answer with the six digits only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        )
    else:
        head_str = CODE_SENTENCE
        tail_str = QUESTION
    head_toks = post_json(url + '/tokenize', {'content': head_str, 'add_special': False, 'parse_special': True}, timeout_s)['tokens']
    filler_toks = post_json(url + '/tokenize', {'content': FILLER, 'add_special': False, 'parse_special': False}, timeout_s)['tokens']
    tail_toks = post_json(url + '/tokenize', {'content': tail_str, 'add_special': False, 'parse_special': True}, timeout_s)['tokens']
    room = target_tokens - len(head_toks) - len(tail_toks)
    if room <= 0:
        raise ValueError(f'target_tokens too small: {target_tokens}')
    repeats = (room + len(filler_toks) - 1) // len(filler_toks)
    mid = (filler_toks * repeats)[:room]
    prompt = head_toks + mid + tail_toks
    if len(prompt) != target_tokens:
        raise ValueError(f'prompt token count mismatch: {len(prompt)} != {target_tokens}')
    return prompt


def check_python_sum_cubes(reply: str) -> tuple[bool, str]:
    match = re.search(r'def\s+sum_cubes\s*\([^)]*\)\s*:[\s\S]*', reply)
    if not match:
        return False, 'missing_def_sum_cubes'
    code = match.group(0).split('```')[0]
    lines = []
    for idx, line in enumerate(code.splitlines()):
        if idx > 0 and line and not line.startswith((' ', '\t')):
            break
        lines.append(line)
    func_src = '\n'.join(lines)
    ns: dict = {}
    try:
        exec(compile(func_src, '<model_reply>', 'exec'), {'__builtins__': {'int': int, 'float': float, 'pow': pow}}, ns)
        fn = ns.get('sum_cubes')
        if not callable(fn):
            return False, 'sum_cubes_not_callable'
        if fn(2, 3) != 35 or fn(-1, 4) != 63:
            return False, f'sum_cubes_wrong_output: {fn(2, 3)}, {fn(-1, 4)}'
    except (SyntaxError, NameError, TypeError, ValueError, ZeroDivisionError) as exc:
        return False, f'sum_cubes_exec_error:{type(exc).__name__}'
    return True, 'ok'


def run_cell(cell: dict, build_bin: Path, spert_lib: Path, tcm_dir: Path, attempt_dir: Path) -> dict:
    attempt_dir.mkdir(parents=True, exist_ok=False)
    result = {
        'cell_id': cell['cell_id'],
        'status': 'failed',
        'failure_reason': None,
        'metrics': {},
        'quality': {},
    }

    if mem_available_kib() < STARTUP_AVAILABLE_KIB:
        result['failure_reason'] = 'low_available_memory'
        save_json(attempt_dir / 'attempt_result.json', result)
        return result

    server_bin = build_bin / 'llama-server'
    cpu_lib = build_bin / 'libggml-cpu.so.0.16.0'
    model_path = Path(cell['model_path'])
    port = int(cell['port'])
    url = f'http://127.0.0.1:{port}'
    n_threads = int(cell['threads'])
    kv_type = cell['kv_type']
    context_len = int(cell.get('context', 12288))
    env = build_clean_env(build_bin, spert_lib, tcm_dir, cell.get('env_extra', {}))

    argv = [
        str(server_bin),
        '-m', str(model_path),
        '--alias', 'local',
        '--host', '127.0.0.1',
        '--port', str(port),
        '-c', str(context_len),
        '-ngl', '0',
        '-np', '1',
        '-fa', 'on',
        '-b', '64',
        '-ub', '32',
        '-t', str(n_threads),
        '-tb', str(n_threads),
        '-ctk', kv_type,
        '-ctv', kv_type,
    ]
    save_json(attempt_dir / 'launch.json', {
        'argv': argv,
        'env_extra': cell.get('env_extra', {}),
        'ld_library_path': env['LD_LIBRARY_PATH'],
    })

    log_file = (attempt_dir / 'server.log').open('w', encoding='utf-8')
    proc = subprocess.Popen(
        argv,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    stop_event = threading.Event()
    rss_samples: list[int] = []
    hwm_peak = 0
    monitor_violation: list[str] = []
    deadline = time.monotonic() + float(cell.get('deadline_s', 900))

    def monitor_loop() -> None:
        nonlocal hwm_peak
        while not stop_event.wait(0.5):
            if proc.poll() is not None:
                break
            rss, hwm = proc_rss_and_hwm_kib(proc.pid)
            if rss is not None:
                rss_samples.append(rss)
            if hwm is not None:
                hwm_peak = max(hwm_peak, hwm)
            avail = mem_available_kib()
            if avail < AVAILABLE_FLOOR_KIB:
                monitor_violation.append('available_memory_below_1gib')
                proc.terminate()
                break
            if rss is not None and rss > RSS_LIMIT_KIB:
                monitor_violation.append('rss_above_12gib')
                proc.terminate()
                break
            if time.monotonic() > deadline:
                monitor_violation.append('worker_deadline_exceeded')
                proc.terminate()
                break

    mon = threading.Thread(target=monitor_loop, daemon=True)
    mon.start()

    try:
        wait_server_ready(proc, url, timeout_s=180.0)
        lib_ok, lib_detail = verify_loaded_cpu_lib(proc.pid, cpu_lib, cell.get('expected_cpu_sha256', ''))
        result['lib_verification'] = {'ok': lib_ok, 'detail': lib_detail}
        if not lib_ok:
            result['failure_reason'] = lib_detail
            return result

        kind = cell['kind']
        req_timeout = max(30.0, deadline - time.monotonic())
        if kind == 'timing_recall':
            prompt_tokens = int(cell['prompt_tokens'])
            n_predict = int(cell.get('n_predict', 64))
            chatml_nothink = bool(cell.get('chatml_nothink', False))
            prompt = build_exact_prompt(url, prompt_tokens, req_timeout, chatml_nothink=chatml_nothink)
            payload = {
                'prompt': prompt,
                'n_predict': n_predict,
                'temperature': 0.0,
                'seed': 42,
                'cache_prompt': False,
                'stream': True,
                'ignore_eos': True,
            }
            comp = post_stream_completion(url + '/completion', payload, req_timeout)
            timings = comp['timings']
            prompt_n = int(timings.get('prompt_n', comp['tokens_evaluated'] or 0))
            predicted_n = int(timings.get('predicted_n', comp['tokens_predicted'] or 0))
            _, hwm_now = proc_rss_and_hwm_kib(proc.pid)
            if hwm_now is not None:
                hwm_peak = max(hwm_peak, hwm_now)

            result['metrics'] = {
                'prompt_n': prompt_n,
                'predicted_n': predicted_n,
                'prompt_ms': timings.get('prompt_ms'),
                'prompt_per_second': timings.get('prompt_per_second'),
                'predicted_ms': timings.get('predicted_ms'),
                'predicted_per_second': timings.get('predicted_per_second'),
                'client_ttft_ms': comp['client_ttft_ms'],
                'client_total_ms': comp['client_total_ms'],
                'peak_vmhwm_kib': hwm_peak,
            }
            head_digits = re.sub(r'[^0-9]', '', comp['content'][:96])
            recall_ok = ACCESS_CODE in head_digits
            result['quality'] = {
                'recall_ok': recall_ok,
                'reply_prefix': comp['content'][:80],
            }
            if prompt_n != prompt_tokens or predicted_n != n_predict:
                result['failure_reason'] = f'output_truncated:{prompt_n}/{predicted_n}'
                return result
            if not recall_ok:
                result['failure_reason'] = 'quality_failure_recall'
                return result
            result['status'] = 'passed'
            return result

        if kind == 'natural_quality':
            qa_resp = post_json(
                url + '/v1/chat/completions',
                {
                    'model': 'local',
                    'messages': [{'role': 'user', 'content': 'What is the capital of France, and how many bits are in a 64-bit RISC-V register? Reply concisely.'}],
                    'temperature': 0.0,
                    'seed': 42,
                    'max_tokens': 128,
                    'chat_template_kwargs': {'enable_thinking': False},
                },
                req_timeout,
            )
            qa_text = qa_resp['choices'][0]['message']['content']
            qa_ok = ('paris' in qa_text.lower()) and ('64' in qa_text)

            code_resp = post_json(
                url + '/v1/chat/completions',
                {
                    'model': 'local',
                    'messages': [{'role': 'user', 'content': 'Write a Python function sum_cubes(a, b) that returns a**3 + b**3. Reply with Python code only.'}],
                    'temperature': 0.0,
                    'seed': 42,
                    'max_tokens': 128,
                    'chat_template_kwargs': {'enable_thinking': False},
                },
                req_timeout,
            )
            code_text = code_resp['choices'][0]['message']['content']
            code_ok, code_detail = check_python_sum_cubes(code_text)

            _, hwm_now = proc_rss_and_hwm_kib(proc.pid)
            if hwm_now is not None:
                hwm_peak = max(hwm_peak, hwm_now)
            result['metrics'] = {'peak_vmhwm_kib': hwm_peak}
            result['quality'] = {
                'qa_ok': qa_ok,
                'qa_reply': qa_text,
                'code_ok': code_ok,
                'code_detail': code_detail,
                'code_reply': code_text,
            }
            if not (qa_ok and code_ok):
                result['failure_reason'] = f'natural_quality_failure:qa={qa_ok},code={code_detail}'
                return result
            result['status'] = 'passed'
            return result

        if kind == 'multi_turn':
            msgs = [{'role': 'user', 'content': CODE_SENTENCE.strip()}]
            turn1 = post_json(url + '/v1/chat/completions', {
                'model': 'local', 'messages': list(msgs), 'temperature': 0.0, 'seed': 42,
                'max_tokens': 64, 'chat_template_kwargs': {'enable_thinking': False}}, req_timeout)
            msgs.append({'role': 'assistant', 'content': turn1['choices'][0]['message']['content']})
            msgs.append({'role': 'user', 'content': 'Write a Python function sum_cubes(a, b) that returns a**3 + b**3. Reply with Python code only.'})
            turn2 = post_json(url + '/v1/chat/completions', {
                'model': 'local', 'messages': list(msgs), 'temperature': 0.0, 'seed': 42,
                'max_tokens': 128, 'chat_template_kwargs': {'enable_thinking': False}}, req_timeout)
            code_text = turn2['choices'][0]['message']['content']
            code_ok, code_detail = check_python_sum_cubes(code_text)
            msgs.append({'role': 'assistant', 'content': code_text})
            msgs.append({'role': 'user', 'content': 'What is the access code for this session? Answer with the six digits only.'})
            turn3 = post_json(url + '/v1/chat/completions', {
                'model': 'local', 'messages': list(msgs), 'temperature': 0.0, 'seed': 42,
                'max_tokens': 32, 'chat_template_kwargs': {'enable_thinking': False}}, req_timeout)
            answer = turn3['choices'][0]['message']['content']
            recall_ok = ACCESS_CODE in re.sub(r'[^0-9]', '', answer[:96])
            _, hwm_now = proc_rss_and_hwm_kib(proc.pid)
            if hwm_now is not None:
                hwm_peak = max(hwm_peak, hwm_now)
            result['metrics'] = {'peak_vmhwm_kib': hwm_peak}
            result['quality'] = {
                'recall_ok': recall_ok,
                'code_ok': code_ok,
                'code_detail': code_detail,
                'answer_prefix': answer[:80],
            }
            if not (recall_ok and code_ok):
                result['failure_reason'] = f'multi_turn_failure:recall={recall_ok},code={code_detail}'
                return result
            result['status'] = 'passed'
            return result

        raise ValueError(f'unknown cell kind: {kind}')
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, socket.timeout, OSError,
            json.JSONDecodeError) as exc:
        if monitor_violation:
            result['failure_reason'] = monitor_violation[0]
        else:
            result['failure_reason'] = f'operational_error:{type(exc).__name__}:{exc}'
        return result
    finally:
        stop_event.set()
        mon.join(timeout=3.0)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        result['server_exit_code'] = proc.returncode
        log_file.close()
        save_json(attempt_dir / 'attempt_result.json', result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell-json', type=Path, required=True)
    parser.add_argument('--build-bin', type=Path, required=True)
    parser.add_argument('--spert-lib', type=Path, required=True)
    parser.add_argument('--tcm-dir', type=Path, required=True)
    parser.add_argument('--attempt-dir', type=Path, required=True)
    args = parser.parse_args()

    cell = json.loads(args.cell_json.read_text(encoding='utf-8'))
    res = run_cell(
        cell,
        args.build_bin.resolve(),
        args.spert_lib.resolve(),
        args.tcm_dir.resolve(),
        args.attempt_dir.resolve(),
    )
    return 0 if res['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

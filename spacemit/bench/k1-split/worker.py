"""Run one K1 trial in a separate memory control group."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import board_worker as base

BUDGET = 8_000_000_000
RESERVE = 1_000_000_000
CAP = BUDGET - RESERVE
POLL = 0.05


def used():
    info = {key: int(value.split()[0]) for key, value in
            (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
    return (info['MemTotal'] - info['MemAvailable']) * 1024


def request(cell, url, folder, prompt=None):
    deadline = cell['deadline_s']
    if prompt is None:
        tokens = base.build_exact_prompt(url, cell['prompt_tokens'], deadline, chatml_nothink=True)
    else:
        tokens = base.post_json(url + '/tokenize', dict(content=prompt, add_special=False, parse_special=True),
                                deadline)['tokens']
    payload = dict(prompt=tokens, n_predict=cell['n_predict'], seed=42, temperature=0.0,
                   stream=True, ignore_eos=prompt is None, cache_prompt=False, return_tokens=True)
    base.save_json(folder / 'request.json', payload)
    req = urllib.request.Request(url + '/completion', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    answer = []
    first = None
    last = {}
    token_ids = []
    with (folder / 'output.sse').open('xb', buffering=0) as log:
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=deadline) as reply:
            for line in reply:
                log.write(line)
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                last = json.loads(data)
                token_ids.extend(last['tokens'])
                if last.get('content'):
                    if first is None:
                        first = time.monotonic()
                    answer.append(last['content'])
        elapsed = time.monotonic() - start
    if not last.get('stop') or first is None:
        raise RuntimeError('incomplete_stream')
    if prompt is None and len(token_ids) != cell['n_predict']:
        raise RuntimeError('missing_tokens')
    if prompt is not None and (last['stop_type'] != 'eos' or last['truncated']):
        raise RuntimeError('chat_incomplete')
    return ''.join(answer), last['timings'], (first - start) * 1000, elapsed * 1000


def dialogue(cell, url, folder):
    history = ''
    turns = []
    for i, (question, expected) in enumerate(cell['turns']):
        path = folder / str(i)
        path.mkdir()
        history += f'<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        answer, metrics, ttft, elapsed = request(cell, url, path, history)
        turns.append(dict(reply=answer, correct=answer.strip() == expected, metrics=metrics,
                          client_ttft_ms=ttft, client_total_ms=elapsed))
        history += answer + '<|im_end|>\n'
    return dict(turns=turns, correct=all(t['correct'] for t in turns))


def trial(cell, args, result):
    folder = args.attempt_dir
    group = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[1])
    cap = int((group / 'memory.max').read_text())
    swap = int((group / 'memory.swap.max').read_text())
    if cap > CAP or swap:
        raise RuntimeError('invalid_memory_control')
    before = used()
    memory = result['memory'] = dict(scope_limit=cap, swap_limit=swap, idle=before, poll_s=POLL)
    if before > RESERVE:
        raise RuntimeError('idle_over_reserve')

    binary = args.build_bin
    server = binary / 'llama-server'
    threads = str(cell['threads'])
    port = str(cell['port'])
    url = 'http://127.0.0.1:' + port
    env = base.build_clean_env(binary, args.spert_lib, args.tcm_dir, cell['env_extra'])
    cmd = [str(server), '-m', cell['model_path'], '--alias', 'local', '--host', '127.0.0.1',
           '--port', port, '-c', str(cell['context']), '-ngl', '0', '-np', '1', '-fa', 'on',
           '-b', '64', '-ub', '32', '-t', threads, '-tb', threads,
           '-ctk', cell['kv_type'], '-ctv', cell['kv_type']]
    base.save_json(folder / 'launch.json', dict(argv=cmd, libs=env['LD_LIBRARY_PATH'], extra=cell['env_extra']))
    log = folder / 'server.log'
    with log.open('xb') as stream:
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + cell['deadline_s']
    try:
        with (folder / 'memory.csv').open('x', buffering=1) as trace:
            trace.write('time,used_B,rss_KiB,hwm_KiB,scope_B\n')
            def sample():
                rss, hwm = base.proc_rss_and_hwm_kib(proc.pid)
                board = used()
                scope = int((group / 'memory.current').read_text())
                trace.write(f'{time.monotonic()},{board},{rss},{hwm},{scope}\n')
                if hwm is None or proc.poll() is not None:
                    raise RuntimeError('server_exit')
                memory['hwm'] = max(memory.get('hwm', 0), hwm * 1024)
                memory['used_peak'] = max(memory.get('used_peak', 0), board)
                if board >= BUDGET or memory['hwm'] > CAP:
                    raise RuntimeError('memory_over_budget')
                if time.monotonic() >= deadline:
                    raise TimeoutError('deadline')

            client = subprocess.Popen([sys.executable, '-B', __file__, 'client', str(folder), url,
                                       str(args.cell_json), str(binary), str(proc.pid)])
            try:
                while client.poll() is None:
                    sample()
                    time.sleep(POLL)
                sample()
                if client.returncode:
                    raise RuntimeError(f'client_exit_{client.returncode}')
            finally:
                if client.poll() is None:
                    client.kill()
                    client.wait()
                result['client_exit'] = client.returncode
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        result['server_exit'] = proc.returncode
        memory['scope_peak'] = int((group / 'memory.peak').read_text())

    result.update(json.loads((folder / 'response.json').read_text()))
    result['metrics']['peak_vmhwm_kib'] = memory['hwm'] // 1024
    metrics = result['metrics']
    lines = log.read_text(errors='replace').splitlines()
    runs = [line for line in lines if line.startswith('split-run ')]
    memory['packed'] = sum(int(line.split()[-1]) for line in lines if line.startswith('split-pack '))
    result['split_calls_layer0'] = len(runs)
    if cell['arm'] == 'split':
        minimum = cell['n_predict'] - 1 if cell['kind'] == 'timing_recall' else 1
        checks = [(name, f'split-run blk.0.ffn_{name}.weight') for name in ('gate', 'down', 'up')]
        if cell.get('env_extra', {}).get('SPINE_K1_SPLIT_FFN') == '2':
            checks += [(name, f'split-run blk.0.{name}.weight') for name in ('attn_qkv', 'attn_gate', 'ssm_out')]
        for name, marker in checks:
            if runs.count(marker) < minimum:
                raise RuntimeError('missing_split_' + name)
    elif runs or memory['packed']:
        raise RuntimeError('unexpected_split')
    if cell['kind'] == 'chat':
        if not result['quality']['correct']:
            raise RuntimeError('quality_failure_chat')
    elif metrics['prompt_n'] != cell['prompt_tokens'] or metrics['predicted_n'] != cell['n_predict']:
        raise RuntimeError('output_truncated')
    elif not result['quality']['recall_ok']:
        raise RuntimeError('quality_failure_recall')
    if proc.returncode not in (0, -15):
        raise RuntimeError('server_shutdown')
    result['status'] = 'passed'


def main():
    if sys.argv[1] == 'client':
        folder, url, cell_file, binary, pid = sys.argv[2:]
        cell = json.loads(Path(cell_file).read_text())
        class Server:
            def poll(self):
                return None if Path(f'/proc/{pid}').exists() else 1
        base.wait_server_ready(Server(), url, cell['deadline_s'])
        ok, detail = base.verify_loaded_cpu_lib(int(pid), Path(binary) / 'libggml-cpu.so.0.16.0',
                                                cell['expected_cpu_sha256'])
        if not ok:
            raise RuntimeError(detail)
        if cell['kind'] == 'chat':
            metrics = {}
            quality = dialogue(cell, url, Path(folder))
        else:
            reply, metrics, ttft, elapsed = request(cell, url, Path(folder))
            metrics.update(client_ttft_ms=ttft, client_total_ms=elapsed)
            quality = dict(recall_ok=reply.strip().splitlines()[0] == base.ACCESS_CODE, reply=reply)
        base.save_json(Path(folder) / 'response.json', dict(metrics=metrics, quality=quality, library=detail))
        return 0
    if os.geteuid() != 0:
        os.execvp('sudo', ['sudo', '-n', 'systemd-run', '--scope', '--quiet', '-p', f'MemoryMax={CAP}',
                           '-p', 'MemorySwapMax=0', sys.executable, '-B', *sys.argv])
    parser = argparse.ArgumentParser()
    for option in ('cell-json', 'build-bin', 'spert-lib', 'tcm-dir', 'attempt-dir'):
        parser.add_argument('--' + option, type=Path, required=True)
    args = parser.parse_args()
    args.attempt_dir.mkdir()
    cell = json.loads(args.cell_json.read_text())
    result = dict(cell_id=cell['cell_id'], status='failed', failure_reason=None)
    try:
        trial(cell, args, result)
    except (RuntimeError, TimeoutError, OSError) as error:
        result['failure_reason'] = str(error)
        raise
    finally:
        base.save_json(args.attempt_dir / 'attempt_result.json', result)
    return 0


if __name__ == '__main__':
    sys.exit(main())

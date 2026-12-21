"""Run one K1 trial in a separate memory control group."""
import argparse
from collections import Counter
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
SHUTDOWN_S = 10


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
    base.save_json(folder / 'clock.json', dict(start=start, first=first, end=start + elapsed))
    if not last.get('stop') or first is None:
        raise RuntimeError('incomplete_stream')
    if prompt is None and (len(token_ids) != cell['n_predict'] or last['truncated'] or last['stop_type'] != 'limit'):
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


# GGUF dimensions: layers, hidden, FFN, QKV, gate, key.
MODELS = {'2B': (24, 2048, 6144, 6144, 2048, 512), '4B': (32, 2560, 9216, 8192, 4096, 1024)}
Q4_0_ELEMENTS = 32
Q4_0_BYTES = 18
TILE = 64
OUTPUT_HEAD = 'token_embd.weight'
VOCAB = 248320


def split_settings(cell):
    """Return split mode, prefill share and parallel pack flag for a cell."""
    env = cell['env_extra']
    if cell.get('split_defaults'):
        native = env.get('SPINE_K1_NATIVE_POOL', '1') != '0'
        return (env.get('SPINE_K1_SPLIT_FFN', '2'),
                int(env.get('SPINE_K1_SPLIT_PREFILL', '3')),
                env.get('SPINE_K1_SPLIT_PACK', '1' if native else '0'))
    return (env.get('SPINE_K1_SPLIT_FFN', '0'),
            int(env.get('SPINE_K1_SPLIT_PREFILL', '0')),
            env.get('SPINE_K1_SPLIT_PACK', '0'))


def split_shapes(cell, *, include_head=False):
    """Return the input and output widths of each split matrix."""
    layers, hidden, intermediate, qkv, gate, key = MODELS[cell['model']]
    ffn = dict(ffn_gate=(hidden, intermediate), ffn_down=(intermediate, hidden), ffn_up=(hidden, intermediate))
    linear = dict(attn_qkv=(hidden, qkv), attn_gate=(hidden, gate), ssm_out=(gate, hidden))
    attention = dict(attn_q=(hidden, 2 * gate), attn_k=(hidden, key),
                     attn_v=(hidden, key), attn_output=(gate, hidden))
    all_ops = split_settings(cell)[0] == '2'
    shapes = {}
    if include_head and all_ops and cell['env_extra'].get('SPINE_K1_SPLIT_HEAD') == '1':
        shapes[OUTPUT_HEAD] = (hidden, VOCAB)
    for layer in range(layers):
        ops = ffn.copy()
        if all_ops:
            ops.update(attention if layer % 4 == 3 else linear)
        for op, shape in ops.items():
            shapes[f'blk.{layer}.{op}.weight'] = shape
    return shapes


def split_layout(cell):
    """Return the expected pack records and layer 0 output widths."""
    shapes = split_shapes(cell, include_head=True)
    packs = {name: k * n // Q4_0_ELEMENTS * Q4_0_BYTES // 2 for name, (k, n) in shapes.items()}
    return packs, {name.split('.')[2]: n for name, (_, n) in shapes.items() if name.startswith('blk.0.')}


def prefill_columns(n, share):
    """Round the RVV column count down to a complete tile."""
    return n * share // (16 * TILE) * TILE


def check_split(cell, lines):
    """Check the weights and the layer 0 calls for each phase."""
    effective = [line for line in lines if line.startswith('K1_EFFECTIVE_DEFAULTS ')]
    record = (f"K1_EFFECTIVE_DEFAULTS threads={cell['threads']} batch_threads={cell['threads']} "
              f"batch={cell['batch']} ubatch={cell['ubatch']} context={cell['context']} "
              f"slots=1 flash=1 gpu=0 key={cell['kv_type']} value={cell['kv_type']} mask=7")
    if effective != [record]:
        raise RuntimeError('wrong_settings')
    if any(line.startswith('decode-width ') for line in lines):
        raise RuntimeError('unexpected_projection')
    packs = Counter(line for line in lines if line.startswith('split-pack '))
    parallel = Counter(line for line in lines if line.startswith('split-pack-threads '))
    expected, widths = split_layout(cell)
    head = OUTPUT_HEAD in expected
    layer_compact = cell['env_extra'].get('SPINE_K1_COMPACT_LAYERS', '0')
    if layer_compact not in ('0', '1'):
        raise RuntimeError('layer_setting')
    if layer_compact == '1':
        share = split_settings(cell)[1]
        for name, (k, n) in split_shapes(cell).items():
            expected[name] = (n // 2 - prefill_columns(n, share)) * (k // Q4_0_ELEMENTS) * Q4_0_BYTES
    if head and cell['compact_head']:
        expected[OUTPUT_HEAD] = 0
    if packs != Counter(f'split-pack {name} {size}' for name, size in expected.items()):
        raise RuntimeError('split_pack')
    if parallel != Counter(f"split-pack-threads blk.0.{op}.weight {cell['threads']}" for op in widths):
        raise RuntimeError('parallel_pack')
    starts = [i for i, line in enumerate(lines) if 'processing task,' in line]
    if len(starts) != 1:
        raise RuntimeError('split_requests')
    share = split_settings(cell)[1]
    columns = {f'blk.0.{op}.weight': prefill_columns(n, share) for op, n in widths.items()}
    request = lines[starts[0]:]
    if (request.count('split-four active') != 1 or 'split-four-short active' in lines
            or request.count('split-duo active') != 1):
        raise RuntimeError('wrong_dispatch')
    projections = [s for s in request if s.startswith('split-head')]
    if projections != [f'split-head {OUTPUT_HEAD} {VOCAB // 2}'] * (cell['n_predict'] if head else 0):
        raise RuntimeError('output_head')
    if any(s.startswith('split-head') and (not head or s != f'split-head {OUTPUT_HEAD} {VOCAB // 2}') for s in lines[:starts[0]]):
        raise RuntimeError('head_warmup')
    rows = {weight: [] for weight in columns}
    for line in request:
        if line.startswith('split-run '):
            weight = line.removeprefix('split-run ')
            count = 1
        elif line.startswith('split-prefill '):
            try:
                _, weight, count, width = line.split()
                count, width = int(count), int(width)
            except ValueError as error:
                raise RuntimeError('prefill_record') from error
            if columns.get(weight) != width or count <= 1:
                raise RuntimeError('prefill_width')
        else:
            continue
        if weight not in rows:
            raise RuntimeError('unexpected_projection')
        rows[weight].append(count)
    sequence = cell['prompt_rows'] + [1] * (cell['n_predict'] - 1)
    if any(r != sequence for r in rows.values()):
        raise RuntimeError('projection_sequence')
    return sum(expected.values()), sum(seq.count(1) for seq in rows.values())


def valid_scope_peak(sampled, kernel_peak, limit):
    """Check both cgroup peak records against the scope limit."""
    return 0 < sampled <= limit and 0 < kernel_peak <= limit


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
           '-b', str(cell['batch']), '-ub', str(cell['ubatch']), '-t', threads, '-tb', threads,
           '-ctk', cell['kv_type'], '-ctv', cell['kv_type']]
    cmd.extend(cell['flags'])
    base.save_json(folder / 'launch.json', dict(argv=cmd, libs=env['LD_LIBRARY_PATH'], extra=cell['env_extra']))
    log = folder / 'server.log'
    with log.open('xb') as stream:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + cell['deadline_s']
    try:
        with (folder / 'memory.csv').open('x', buffering=1) as trace:
            trace.write('time,used_B,rss_KiB,hwm_KiB,scope_B\n')
            def sample():
                rss, hwm = base.proc_rss_and_hwm_kib(proc.pid)
                board = used()
                scope = int((group / 'memory.current').read_text())
                memory['scope_sample_peak'] = max(memory.get('scope_sample_peak', 0), scope)
                trace.write(f'{time.monotonic()},{board},{rss},{hwm},{scope}\n')
                if hwm is None or proc.poll() is not None:
                    raise RuntimeError('server_exit')
                memory['hwm'] = max(memory.get('hwm', 0), hwm * 1024)
                memory['used_peak'] = max(memory.get('used_peak', 0), board)
                if board >= BUDGET:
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
                proc.wait(timeout=SHUTDOWN_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        lifetime_ms = (time.monotonic() - start) * 1000
        result['server_exit'] = proc.returncode
        memory['scope_kernel_peak'] = int((group / 'memory.peak').read_text())
        memory['scope_peak'] = max(memory['scope_sample_peak'], memory['scope_kernel_peak'])

    result.update(json.loads((folder / 'response.json').read_text()))
    result['metrics']['peak_vmhwm_kib'] = memory['hwm'] // 1024
    metrics = result['metrics']
    lines = log.read_text(errors='replace').splitlines()
    metrics['server_lifetime_ms'] = lifetime_ms
    memory['packed'], result['split_calls_layer0'] = check_split(cell, lines)
    if not valid_scope_peak(memory['scope_sample_peak'], memory['scope_kernel_peak'], memory['scope_limit']):
        raise RuntimeError('scope_peak')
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

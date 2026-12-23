"""Run one K1 trial in a separate memory control group."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import urllib.request

import board_worker as base

BUDGET = 8_000_000_000
RESERVE = 1_000_000_000
CAP = BUDGET - RESERVE
POLL = 0.05
MICROBATCH = 32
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
    decoded = 0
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
                if prompt is None:
                    decoded += len(last['tokens'])
                elif not last['stop']:
                    # The server waits for a complete UTF-8 character before it sends text.
                    step = last['tokens_predicted'] - decoded
                    text = last['content']
                    if (len(last['tokens']) != 1 or step < 1 or
                            (step > 1 and (text.isascii() or step > len(text.encode())))):
                        raise RuntimeError('chat_stream_gap')
                    decoded = last['tokens_predicted']
                if last.get('content'):
                    if first is None:
                        first = time.monotonic()
                    answer.append(last['content'])
        elapsed = time.monotonic() - start
    if not last.get('stop') or first is None:
        raise RuntimeError('incomplete_stream')
    if prompt is None and decoded != cell['n_predict']:
        raise RuntimeError('missing_tokens')
    if prompt is not None and (last['stop_type'] != 'eos' or last['truncated']):
        raise RuntimeError('chat_incomplete')
    if prompt is not None and (last['timings']['predicted_n'] != decoded or
                               last['timings']['prompt_n'] != len(tokens)):
        raise RuntimeError('chat_token_count')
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


SPLIT_DEN = 16
SPLIT_MTP_DEFAULT = '1'


def _share_cols(n, share):
    """Return the RVV column count rounded down to complete 64-col tiles."""
    return (n // TILE) * share // SPLIT_DEN * TILE


def _parse_share(env, name, default_val):
    raw = env.get(name)
    if raw is None:
        return default_val
    val = int(raw)
    if not 0 <= val < SPLIT_DEN:
        raise RuntimeError(f'bad_share_{name}')
    return val


def split_settings(cell):
    """Return split mode, prefill/decode/head/verify shares, parallel pack, and split_mtp flag."""
    env = cell['env_extra']
    if cell.get('split_defaults'):
        native = env.get('SPINE_K1_NATIVE_POOL', '1') != '0'
        mode = env.get('SPINE_K1_SPLIT_FFN', '2')
        prefill = _parse_share(env, 'SPINE_K1_SPLIT_PREFILL', 6)
        decode_default = 9 if cell.get('model') == '2B' else 8
        decode = _parse_share(env, 'SPINE_K1_SPLIT_DECODE', decode_default)
        head_decode = _parse_share(env, 'SPINE_K1_SPLIT_HEAD_DECODE', decode)
        verify = _parse_share(env, 'SPINE_K1_SPLIT_VERIFY', 8)
        pack = env.get('SPINE_K1_SPLIT_PACK', '1' if native else '0')
        split_mtp = env.get('SPINE_K1_SPLIT_MTP', SPLIT_MTP_DEFAULT)
        return mode, prefill, decode, head_decode, verify, pack, split_mtp
    return (env.get('SPINE_K1_SPLIT_FFN', '0'), 0, 0, 0, 0,
            env.get('SPINE_K1_SPLIT_PACK', '0'),
            env.get('SPINE_K1_SPLIT_MTP', SPLIT_MTP_DEFAULT))


def compact_settings(cell, mode=None):
    """Return output-head split, compact-head, and compact-layer settings."""
    if mode is None:
        mode = split_settings(cell)[0]
    default_on = bool(cell.get('compact_defaults', False))
    env = cell['env_extra']
    head = env.get('SPINE_K1_SPLIT_HEAD', '1' if default_on and mode == '2' else '0')
    compact_head = cell.get('compact_head', default_on and head == '1')
    layer = env.get('SPINE_K1_COMPACT_LAYERS', '1' if default_on else '0')
    if (head not in ('0', '1') or not isinstance(compact_head, bool) or
            (compact_head and (mode != '2' or head != '1'))):
        raise RuntimeError('head_setting')
    if layer not in ('0', '1'):
        raise RuntimeError('layer_setting')
    return head, compact_head, layer


def _read_gguf_tensor_shape(path, target_name):
    """Read a single tensor's shape [ne0, ne1, ...] from a GGUF v3 header."""
    with open(path, 'rb') as fh:
        magic = fh.read(4)
        if magic != b'GGUF':
            raise RuntimeError('bad_gguf_magic')
        ver, n_tensors, n_kv = struct.unpack('<IQQ', fh.read(20))
        if ver != 3:
            raise RuntimeError('bad_gguf_version')
        def rstr():
            (ln,) = struct.unpack('<Q', fh.read(8))
            return fh.read(ln).decode('utf-8')
        def skip(vt):
            if vt in (0, 1, 7):
                fh.seek(1, 1)
            elif vt in (2, 3):
                fh.seek(2, 1)
            elif vt in (4, 5, 6):
                fh.seek(4, 1)
            elif vt == 8:
                (ln,) = struct.unpack('<Q', fh.read(8))
                fh.seek(ln, 1)
            elif vt == 9:
                et, cnt = struct.unpack('<IQ', fh.read(12))
                for _ in range(cnt):
                    skip(et)
            elif vt in (10, 11, 12):
                fh.seek(8, 1)
            else:
                raise RuntimeError(f'bad_gguf_value_type_{vt}')
        for _ in range(n_kv):
            rstr()
            (vt,) = struct.unpack('<I', fh.read(4))
            skip(vt)
        for _ in range(n_tensors):
            nm = rstr()
            (nd,) = struct.unpack('<I', fh.read(4))
            dims = struct.unpack(f'<{nd}Q', fh.read(8 * nd))
            fh.seek(12, 1)
            if nm == target_name:
                return dims
    return None


def split_shapes(cell, *, include_head=False, mode=None, head=None, split_mtp=SPLIT_MTP_DEFAULT):
    """Return the input and output widths of each split matrix."""
    layers, hidden, intermediate, qkv, gate, key = MODELS[cell['model']]
    ffn = dict(ffn_gate=(hidden, intermediate), ffn_down=(intermediate, hidden), ffn_up=(hidden, intermediate))
    linear = dict(attn_qkv=(hidden, qkv), attn_gate=(hidden, gate), ssm_out=(gate, hidden))
    attention = dict(attn_q=(hidden, 2 * gate), attn_k=(hidden, key),
                     attn_v=(hidden, key), attn_output=(gate, hidden))
    if mode is None:
        mode = split_settings(cell)[0]
    all_ops = mode == '2'
    shapes = {}
    if include_head and all_ops:
        if head is None:
            head = compact_settings(cell, mode)[0]
        if head == '1':
            shapes[OUTPUT_HEAD] = (hidden, VOCAB)
    for layer in range(layers):
        ops = ffn.copy()
        if all_ops:
            ops.update(attention if layer % 4 == 3 else linear)
        for op, shape in ops.items():
            shapes[f'blk.{layer}.{op}.weight'] = shape
    if all_ops and split_mtp == '1':
        mtp_ops = ffn.copy()
        mtp_ops.update(attention)
        mtp_ops['nextn.eh_proj'] = (2 * hidden, hidden)
        shh_name = f'blk.{layers}.nextn.shared_head_head.weight'
        shh_shape = None
        if 'mtp_head_vocab' in cell:
            shh_shape = (hidden, int(cell['mtp_head_vocab']))
        elif cell.get('model_path') and Path(cell['model_path']).exists():
            dims = _read_gguf_tensor_shape(cell['model_path'], shh_name)
            if dims is not None and len(dims) == 2 and dims[1] % (8 * TILE) == 0:
                shh_shape = (int(dims[0]), int(dims[1]))
        for op, shape in mtp_ops.items():
            if shape[1] % (8 * TILE) == 0:
                shapes[f'blk.{layers}.{op}.weight'] = shape
        if shh_shape is not None:
            shapes[shh_name] = shh_shape
    return shapes


def split_layout(cell, *, settings=None, compact=None):
    """Return the expected pack records and layer 0 output widths."""
    if settings is None:
        settings = split_settings(cell)
    mode, prefill, decode, head_decode, verify, pack, split_mtp = settings
    if compact is None:
        compact = compact_settings(cell, mode)
    head, compact_head, compact_layers = compact
    shapes = split_shapes(cell, include_head=True, mode=mode, head=head, split_mtp=split_mtp)
    packs = {}
    for name, (k, n) in shapes.items():
        if name == OUTPUT_HEAD:
            overlap = 0
        else:
            p_cols = _share_cols(n, prefill)
            d_cols = _share_cols(n, decode)
            v_cols = _share_cols(n, verify)
            pack_cols = max(p_cols, d_cols, v_cols)
            ime_cols = n - min(p_cols, d_cols, v_cols) if compact_layers == '1' else n
            overlap = ime_cols + pack_cols - n
        packs[name] = k // Q4_0_ELEMENTS * Q4_0_BYTES * overlap
    if compact_head and OUTPUT_HEAD in packs:
        packs[OUTPUT_HEAD] = 0
    return packs, {name.split('.')[2]: n for name, (_, n) in shapes.items() if name.startswith('blk.0.')}


def prefill_columns(n, share):
    """Round the RVV column count down to a complete tile."""
    return _share_cols(n, share)


def mtp_flags(cell):
    """Select fixed-length MTP for a chat test with a trace."""
    if 'mtp_max' not in cell:
        return []
    limit = cell['mtp_max']
    env = cell['env_extra']
    p_min = cell.get('mtp_p_min', 0.0)
    if (cell['kind'] != 'chat' or type(limit) is not int or not 0 < limit < MICROBATCH or
            isinstance(p_min, bool) or not isinstance(p_min, (int, float)) or
            not 0.0 <= float(p_min) <= 1.0 or
            env.get('SPINE_SPEC_RS') not in ('0', '1') or env.get('LLAMA_TRACE') != '1'):
        raise RuntimeError('mtp_settings')
    return ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(limit),
            '--spec-draft-p-min', f'{float(p_min):.6g}']


def mtp_rows(lines, metrics, limit, snapshots, allow_early_stop=False):
    """Check each draft and return the target batch sizes in order."""
    rows = []
    pending = None
    proposed = first = reported = emitted = replays = accepted = 0
    for line in lines:
        if re.search(r'\bE spec\s', line):
            raise RuntimeError('mtp_server_error')
        event = re.search(r'accepted\s+(\d+)/\s*(\d+) draft tokens( \(restore checkpoint\))?$', line)
        if not event:
            continue
        accepted, size = int(event[1]), int(event[2])
        restore = bool(event[3])
        if not 0 < size <= limit or accepted > size or restore != (not snapshots and accepted < size):
            raise RuntimeError('mtp_event')
        if pending is None:
            proposed += size
            first += accepted
        else:
            if size != pending:
                raise RuntimeError('mtp_replay')
            replays += 1
        rows.append(size + 1)
        pending = accepted + 1 if restore else None
        if not restore:
            reported += accepted
            emitted += accepted + 1
    if ((not rows and not allow_early_stop) or pending is not None or
            proposed != metrics.get('draft_n') or
            reported != metrics.get('draft_n_accepted')):
        raise RuntimeError('mtp_totals')
    # The final batch can include tokens after the end of the answer.
    decoded = metrics['predicted_n'] - 1
    if decoded < emitted - accepted:
        raise RuntimeError('mtp_output')
    # Direct decode can finish the request after the server stops drafts.
    if allow_early_stop:
        metrics.update(first_accepted=first, replay_batches=replays,
                       mtp_emitted=emitted, mtp_last_accepted=accepted,
                       target_rows=sum(rows), target_batches=len(rows))
        return rows
    rows.extend([1] * (decoded - emitted))
    metrics.update(first_accepted=first, replay_batches=replays, target_rows=sum(rows), target_batches=len(rows))
    return rows


def check_split(cell, lines, turns):
    """Check the weights and the layer 0 calls for each phase."""
    mode, prefill_s, decode_s, head_decode_s, verify_s, pack, _split_mtp = settings = split_settings(cell)
    compact = compact_settings(cell, mode)
    packs = Counter(line for line in lines if line.startswith('split-pack '))
    parallel = Counter(line for line in lines if line.startswith('split-pack-threads '))
    head_calls = [i for i, line in enumerate(lines) if line.startswith('split-head')]
    if mode == '0':
        if 'mtp_max' in cell:
            raise RuntimeError('mtp_requires_split')
        if packs or parallel or head_calls or any(line.startswith(('split-prefill ', 'split-run ', 'decode-width ')) for line in lines):
            raise RuntimeError('unexpected_split')
        return 0, 0

    expected, widths = split_layout(cell, settings=settings, compact=compact)
    expected_head_ime = VOCAB - _share_cols(VOCAB, head_decode_s)
    if head_calls and (OUTPUT_HEAD not in expected or
                       any(lines[i] != f'split-head {OUTPUT_HEAD} {expected_head_ime}' for i in head_calls)):
        raise RuntimeError('output_head')
    if packs != Counter(f'split-pack {name} {size}' for name, size in expected.items()):
        raise RuntimeError('split_pack')
    if pack == '1':
        if parallel != Counter(f"split-pack-threads blk.0.{op}.weight {cell['threads']}" for op in widths):
            raise RuntimeError('parallel_pack')
    elif parallel:
        raise RuntimeError('unexpected_parallel_pack')

    # A single prompt row uses the decode path.
    requests = turns if cell['kind'] == 'chat' else [
        dict(prompt_n=cell['prompt_tokens'], predicted_n=cell['n_predict'])]
    starts = [i for i, line in enumerate(lines) if 'processing task,' in line]
    if len(starts) != len(requests):
        raise RuntimeError('split_requests')
    p_columns = {f'blk.0.{op}.weight': _share_cols(n, prefill_s) for op, n in widths.items()}
    v_columns = {f'blk.0.{op}.weight': _share_cols(n, verify_s) for op, n in widths.items()}
    columns = p_columns
    trim = cell['env_extra'].get('SPINE_K1_TRIM_DECODE')
    if trim not in (None, '0', '1'):
        raise RuntimeError('decode_setting')
    reduction = TILE * (cell['threads'] // 2) if trim == '1' else 0
    calls = 0
    for start, end, metrics in zip(starts, starts[1:] + [len(lines)], requests):
        prompt, generated = metrics['prompt_n'], metrics['predicted_n']
        runs = Counter()
        observed = Counter()
        batches = {w: [] for w in columns}
        for line in lines[start:end]:
            if line.startswith('split-run '):
                name = line.removeprefix('split-run ')
                runs[name] += 1
                if name in batches:
                    batches[name].append(1)
            elif line.startswith('decode-width '):
                observed[line] += 1
            elif line.startswith('split-prefill '):
                try:
                    _, weight, rows, cols = line.split()
                    rows, cols = int(rows), int(cols)
                except ValueError as error:
                    raise RuntimeError('prefill_record') from error
                want_cols = v_columns.get(weight) if rows <= 15 else p_columns.get(weight)
                if not want_cols or want_cols != cols or not 1 < rows <= MICROBATCH:
                    raise RuntimeError('prefill_shape')
                batches[weight].append(rows)
        # The last prompt row supplies the first output token.
        verify = None
        if 'mtp_max' in cell:
            conf_raw = cell['env_extra'].get('SPINE_SPEC_DSPARK_CONF_MIN', '0')
            try:
                conf_min = float(conf_raw)
            except ValueError as error:
                raise RuntimeError('mtp_settings') from error
            if not 0.0 <= conf_min <= 1.0:
                raise RuntimeError('mtp_settings')
            allow_early_stop = (float(cell.get('mtp_p_min', 0.0)) > 0.0) or (conf_min > 0.0)
            verify = mtp_rows(lines[start:end], metrics, cell['mtp_max'],
                              cell['env_extra']['SPINE_SPEC_RS'] == '1',
                              allow_early_stop=allow_early_stop)
            seq = next(iter(batches.values()))
            prefill_len = None
            total = 0
            for idx, r in enumerate(seq):
                total += r
                if total == prompt:
                    prefill_len = idx + 1
                    break
            if prefill_len is None:
                raise RuntimeError('mtp_projection')
            prefill = seq[:prefill_len]
            tail = seq[prefill_len:]
            if allow_early_stop:
                decoded = metrics['predicted_n'] - 1
                verify_multi = [r for r in verify if r > 1]
                tail_multi = [r for r in tail if r > 1]
                n_direct = sum(1 for r in tail if r == 1)
                if tail_multi != verify_multi:
                    raise RuntimeError('mtp_projection')
                if not verify_multi:
                    if n_direct != decoded:
                        raise RuntimeError('mtp_projection')
                else:
                    overshoot = metrics['mtp_emitted'] + n_direct - decoded
                    if not (0 <= overshoot <= metrics['mtp_last_accepted']):
                        raise RuntimeError('mtp_projection')
                metrics.update(target_rows=sum(tail), target_batches=len(tail))
                expected_heads = 1 + len(tail)
                order_ok = True
            else:
                order_ok = tail == verify
                expected_heads = 1 + len(verify)
            if (not order_ok or
                    (prompt > 1 and all(n == 1 for n in prefill)) or
                    any(other != seq for other in batches.values())):
                raise RuntimeError('mtp_projection')
        else:
            expected_heads = generated
        if OUTPUT_HEAD in expected and sum(start <= i < end for i in head_calls) != expected_heads:
            raise RuntimeError('output_head')
        if verify is None:
            for op in widths:
                weight = f'blk.0.{op}.weight'
                seq = batches[weight]
                if runs[weight] < generated - 1:
                    raise RuntimeError('missing_split_' + op.removeprefix('ffn_'))
                if (prefill_s or verify_s) and (sum(seq) != prompt + generated - 1 or
                                                (prompt > 1 and len(seq) == runs[weight])):
                    raise RuntimeError('missing_prefill_' + op)
        if runs.keys() - columns.keys() or len({runs[w] for w in columns}) != 1:
            raise RuntimeError('split_run_counts')
        if trim is not None or observed:
            # Layer 0 has three wide projections in both models.
            expected_widths = Counter({
                f'decode-width blk.0.{op}.weight {n // 2 - reduction}': runs[f'blk.0.{op}.weight']
                for op, n in widths.items() if op in ('ffn_up', 'ffn_gate', 'attn_qkv')
            })
            if observed != expected_widths:
                raise RuntimeError('decode_width')
        calls += sum(runs.values())
    return sum(expected.values()), calls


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
           '-b', '64', '-ub', str(MICROBATCH), '-t', threads, '-tb', threads,
           '-ctk', cell['kv_type'], '-ctv', cell['kv_type']]
    cmd.extend(mtp_flags(cell))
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
    turns = [t['metrics'] for t in result['quality'].get('turns', [])]
    memory['packed'], result['split_calls_layer0'] = check_split(cell, lines, turns)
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

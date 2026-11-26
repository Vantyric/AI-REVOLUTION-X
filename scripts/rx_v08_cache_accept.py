"""Independent, bounded cache parity acceptance within Float32 computation."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from revolution_x.research import file_sha256, git_commit, write_json
from revolution_x.resources import snapshot
from rx_v08_cache_diagnose import cache_hash, generate
from rx_v08_eval import grade


def case(index, lines):
    a, b = 101 + index * 7, 3 + index % 17
    kind = index % 6
    if kind == 0:
        return 'arithmetic', f'Compute ({a} - {b}) * 2. Give the integer only.', str((a-b)*2), 'number'
    if kind == 1:
        return 'arabic-json', f'JSON فقط. المفتاح left للعدد {a} وright للعدد {b}.', {'left': a, 'right': b}, 'json'
    if kind == 2:
        entry = (index * 7 + 3) % lines
        return 'ledger-retrieval', f'Give the integer stored at record {entry}.', str(137+17*entry), 'number'
    if kind == 3:
        return 'boolean-json', f'Return JSON only with enabled false and count {b}.', {'enabled': False, 'count': b}, 'json'
    if kind == 4:
        return 'python-trace', f'What is printed? print(sum([{a}, {b}, 3][1:])) Give only the integer.', str(b+3), 'number'
    return 'sorting', f'رتب {a} و{b} و{a+9} تنازلياً، بفاصلة إنكليزية بلا فراغات أو شرح.', f'{a+9},{a},{b}', 'exact'


def main():
    output = Path('reports/v08/cache-independent-acceptance.json')
    journal = output.with_suffix('.progress.jsonl')
    if output.exists() or journal.exists():
        raise FileExistsError('Acceptance evidence already exists')
    initial = snapshot()
    if initial['host_available_bytes'] < 6*2**30:
        raise RuntimeError('Insufficient reclaimable host memory before load')
    config = Path('configs/v08/cache-acceptance-budget.json')
    mx.set_memory_limit(12*2**30)
    mx.set_cache_limit(2*2**30)
    model_path = json.loads(Path('runtime/v08/paths.json').read_text())['base']
    start = perf_counter()
    model, tok = load(model_path)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    model.eval()
    load_seconds = perf_counter()-start
    items, groups, resources = [], [], [initial]
    with journal.open('x') as progress:
        for lines in (15, 40, 85, 160):
            system = 'Follow the requested output format. Reference records:\n'+'\n'.join(
                f'Record {i}: {137+17*i}.' for i in range(lines))
            prefix = tok.apply_chat_template([{'role':'system','content':system}], tokenize=True, return_dict=False)
            cache = make_prompt_cache(model)
            tick = perf_counter()
            model(mx.array([prefix]), cache=cache)
            mx.eval([layer.state for layer in cache])
            setup = perf_counter()-tick
            digest = cache_hash(cache)
            offsets = [layer.offset for layer in cache]
            # Untimed warm-up query is outside the acceptance cases.
            warm = tok.apply_chat_template([{'role':'system','content':system}, {'role':'user','content':'Reply with 0 only.'}],
                tokenize=True, return_dict=False, add_generation_prompt=True)
            generate(model, tok, warm)
            generate(model, tok, warm[len(prefix):], deepcopy(cache))
            part = []
            for index in range(60):
                if index % 10 == 0:
                    observed = snapshot()
                    resources.append(observed)
                    if (observed['host_available_bytes'] < 2*2**30 or observed['rss_bytes'] > 14*2**30
                        or observed['host_swap_used_bytes']-initial['host_swap_used_bytes'] > 2*2**30):
                        raise RuntimeError('Cache experiment exceeded the recorded resource guard')
                domain, question, answer, scorer = case(index+100, lines)
                ids = tok.apply_chat_template([{'role':'system','content':system}, {'role':'user','content':question}],
                    tokenize=True, return_dict=False, add_generation_prompt=True)
                assert ids[:len(prefix)] == prefix
                full = generate(model, tok, ids)
                tick = perf_counter()
                clone = deepcopy(cache)
                clone_seconds = perf_counter()-tick
                reused = generate(model, tok, ids[len(prefix):], clone)
                reused['first_seconds'] += clone_seconds
                reused['full_seconds'] += clone_seconds
                unchanged = offsets == [layer.offset for layer in cache] and cache_hash(cache) == digest
                row = {'id':f'independent-{lines}-{index+100}', 'domain':domain,
                    'question':question, 'answer':answer, 'scorer':scorer,
                    'full':full, 'cached':reused, 'token_match':full['tokens']==reused['tokens'],
                    'text_match':full['text']==reused['text'], 'cache_unchanged':unchanged,
                    'full_correct':grade({'scorer':scorer,'answer':answer}, full['text']),
                    'cached_correct':grade({'scorer':scorer,'answer':answer}, reused['text'])}
                progress.write(json.dumps(row,ensure_ascii=False)+'\n')
                progress.flush()
                part.append(row)
                items.append(row)
            group = {'prefix_tokens':len(prefix), 'n':len(part), 'setup_seconds':setup,
                'cache_bytes':sum(layer.nbytes for layer in cache),
                'token_matches':sum(row['token_match'] for row in part),
                'full_correct':sum(row['full_correct'] for row in part),
                'cached_correct':sum(row['cached_correct'] for row in part),
                'full_first_median':median(row['full']['first_seconds'] for row in part),
                'cached_first_median':median(row['cached']['first_seconds'] for row in part),
                'full_total_median':median(row['full']['full_seconds'] for row in part),
                'cached_total_median':median(row['cached']['full_seconds'] for row in part),
                'full_decode_tps_median':median(row['full']['decode_tps'] for row in part),
                'cached_decode_tps_median':median(row['cached']['decode_tps'] for row in part)}
            groups.append(group)
            print(group,flush=True)
    passed = len(items)==240 and all(row['token_match'] and row['cache_unchanged']
        and row['full_correct']==row['cached_correct'] for row in items)
    write_json(output, {'git_commit':git_commit(),'script_sha256':file_sha256(Path(__file__)),
        'configuration_sha256':file_sha256(config),'model_revision':Path(model_path).name,
        'precision':'float32-floating-tensors', 'n':len(items), 'load_seconds':load_seconds,
        'wall_seconds':perf_counter()-start,'peak_mlx_bytes':mx.get_peak_memory(),
        'passes_cache_parity':passed, 'activated_by_default':False,
        'resources':resources+[snapshot()], 'groups':groups,'items':items,
        'limits':'Independent cache parity within Float32. Native-precision output equivalence and free-text semantics are unmeasured.'})
    print('Independent cache parity gate:',passed,flush=True)


if __name__=='__main__':
    import fcntl
    with Path('runtime/v08/metal.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

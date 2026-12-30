#!/usr/bin/env python3
"""Check the published counts against one another and the 0.3.1 module list. No network or GPU."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def data(name):
    return json.loads((HERE / (name + '.json')).read_text(encoding='utf-8'))


def check(ok, label):
    if not ok:
        raise SystemExit('Mismatch: ' + label)


def kernels(cache):
    keys = HERE.parents[2] / 'crates/moe-cli/src/radeon-8060s.keys'
    check(hashlib.sha256(keys.read_bytes()).hexdigest() ==
          '46e6d589ebe0eae29d9a521febbb0b3179c6a0444dc4dbdd4b50da27c06f17bf', 'use the 0.3.1 tree')
    expected = {}
    for line in keys.read_text().splitlines()[1:]:
        name, size, digest = line.split()
        expected[name] = digest
        if cache:
            raw = (cache / name).read_bytes()
            check(len(raw) == int(size) and hashlib.sha256(raw).hexdigest() == digest, name)
    rows = data('kernels')
    check(len(rows) == len(expected) == 1671 and len(set(expected.values())) == 1271, 'inventory')
    check({r['file']: r['sha256'] for r in rows} == expected, 'kernel digests')
    new = [r for r in rows if r['new']]
    check(len(new) == 9, 'new modules')
    for subset, totals, flags in [(rows, [(24086, 25038), (5451, 5823), (26144, 27317)], [5, 106, 174]),
                                  (new, [(280, 280), (40, 40), (112, 112)], [0, 0, 0])]:
        for name, total in zip(('shared', 'barriers', 'buffer'), totals):
            check(all(len(r[name]) == 2 and 0 <= r[name][0] <= r[name][1] for r in subset), name)
            check(tuple(map(sum, zip(*(r[name] for r in subset)))) == total, name + ' coverage')
        for name, count in zip(('shared_aborted', 'buffer_aborted', 'synthetic_address_hit'), flags):
            check(sum(r[name] for r in subset) == count, name)
    layout = data('layout')
    check(len(layout['module_sha256']) == 24 and layout['module_sha256'].items() <= expected.items(), 'layout')
    check(len(layout['matching_words']) == 16 and sum(layout['matching_words'].values()) == 4358144, 'words')
    kv = data('direct-kv')
    check(len(kv) == 6 and sum((x['prefix'] + x['rows']) * 512 for x in kv) == 3901952, 'half-words')
    for x in kv:
        check(x['diff'] == x['reverse_diff'] == 0 and x['guard_intact'], 'KV output')
        check(min(x['offset_diff'], x['missing_diff'], x['unbounded_diff']) > 0, 'KV negative controls')


def plans():
    rows = data('plans')
    check(len(rows) == 32, 'plan count')
    for users in (1, 2, 4, 8):
        for context in (24576, 65536):
            by_case = {x['case']: x['plan'] for x in rows
                       if x['users'] == users and x['plan']['max_context'] == context}
            base = by_case['baseline']
            check(base == by_case['direct_kv'], 'direct_kv plan')
            check(by_case['compact_experts'] == by_case['both'], 'combined plan')
            compact = by_case['both']
            for k in ('held_conversations', 'weight_bytes', 'prefill_chunk'):
                check(base[k] == compact[k], k)
            for k in ('device_bytes_needed', 'heap_room_required'):
                check(base[k] - compact[k] == 798228480, k)
            check(base['runtime_estimate_bytes']['prefill_buffers'] -
                  compact['runtime_estimate_bytes']['prefill_buffers'] == 798228480, 'prefill buffers')
    profile = data('control-profile')
    profile['prefill'].update(compact_experts=True, direct_kv=True)
    check(profile == data('trial-profile') and profile['prefill']['even_rows'], 'profile pair')
    fixed = data('plain')
    for case, delta in [('default', 880803840), ('large', 1048576000)]:
        a, b = fixed['control-' + case], fixed['trial-' + case]
        check(a['weight_bytes'] == b['weight_bytes'] and a['held_conversations'] == b['held_conversations'], case)
        check(a['device_bytes_needed'] - b['device_bytes_needed'] == delta, case)
        check(a['fits_max_device_bytes'] == (case == 'default') and b['fits_max_device_bytes'], case + ' fit')


def assets(directory):
    records = data('assets')
    names = ['LICENSE', 'NOTICE', 'THIRD-PARTY-LICENSES.txt', 'moe', 'moe-bench',
             'moe-kernel-cache-radeon-8060s-970861122b2c.tar.xz']
    check(set(records) == set(names + ['SHA256SUMS']), 'release files')
    sums = ''.join(f"{records[n]['sha256']}  {n}\n" for n in sorted(names)).encode('ascii')
    digest = hashlib.sha256(sums).hexdigest()
    check(digest == '9b98ac1a635cd601361c8bdb85712686cd1bde7d1f210cb820ffa2e4918caa91'
          and records['SHA256SUMS'] == {'bytes': len(sums), 'sha256': digest}, 'release manifest')
    if directory is not None:
        for name, record in records.items():
            path = directory / name
            check(path.is_file() and not path.is_symlink() and path.stat().st_size == record['bytes'], name)
            check(hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], name)
        print('All seven release files match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='also read the seven downloaded release files')
    parser.add_argument('--cache', type=Path, help='also read the extracted kernel-cache directory')
    args = parser.parse_args()
    runs = data('interplay')
    check(set(runs) == {'standard', 'wide'}, 'scenarios')
    check(sum(r['runs'] for r in runs.values()) == 25000 and
          sum(r['requests'] for r in runs.values()) == 354198, 'simulation totals')
    repeats = data('repeats')
    deltas = {'standard': {'given up on the disk': 1, 'written to disk': -1},
              'wide': {'written to disk': 1, 'back from disk': 1, 'continued': 1}}
    check(repeats.keys() == runs.keys(), 'repeat suites')
    for name, run in runs.items():
        expected = run['events'].copy()
        for event, delta in deltas[name].items():
            expected[event] += delta
        check(repeats[name] == dict(run, events=expected), name + ' repeat')
    extra = data('supplement')
    events = extra['simulated_clock']['events']
    check(sum(events[f'probes of {i}'] for i in range(3, 9)) == events['probes measured'] == 3777,
          'additional probe coverage')
    check([(extra[k]['runs'], extra[k]['requests'], extra[k]['findings'])
           for k in ('threaded', 'simulated_clock')] == [(120, 2503, 0), (6000, 96802, 0)],
          'additional random checks')
    controls = extra['controls']
    faults = [v for k, v in controls.items() if k not in ('unchanged', 'runs_per_case')]
    check(controls['unchanged'] == {} and controls['runs_per_case'] == 1500 and len(faults) == 5
          and all(sum(v.values()) > 0 for v in faults), 'negative controls')
    starts = data('checks')['rehearsals']
    check([x['users'] for x in starts] == [1, 2, 4, 8] and sum(x['starts'] for x in starts) == 5812
          and sum(x['switching'] for x in starts) == 113, 'start totals')
    tuning = data('tuning')
    check([(t['users'], t['total']) for t in tuning] == [(1, 31), (2, 17), (4, 17), (8, 17)]
          and all(t['completed'] == list(range(t['total'])) for t in tuning), 'tuning rehearsal')
    plans()
    kernels(args.cache)
    assets(args.assets)
    print('0.3.1: counts, plans and module list agree.' + (' Cache bytes match.' if args.cache else ''))


if __name__ == '__main__':
    main()

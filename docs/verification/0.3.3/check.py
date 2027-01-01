#!/usr/bin/env python3
"""Check the published counts of 0.3.3 against one another and the module list. No network or GPU."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = '36ee8621c9991a065dd3724ff9c55c9f301651e067f00747c167a022069b97a5'


def data(name):
    return json.loads((HERE / (name + '.json')).read_text(encoding='utf-8'))


def check(ok, label):
    if not ok:
        raise SystemExit('Mismatch: ' + label)


def kernels(cache):
    keys = HERE.parents[2] / 'crates/moe-cli/src/radeon-8060s.keys'
    check(hashlib.sha256(keys.read_bytes()).hexdigest() == LIST, 'use the 0.3.3 tree')
    expected = {}
    for line in keys.read_text().splitlines()[1:]:
        name, size, digest = line.split()
        expected[name] = digest
        if cache:
            raw = (cache / name).read_bytes()
            check(len(raw) == int(size) and hashlib.sha256(raw).hexdigest() == digest, name)
    rows = data('kernels')
    check(len(rows) == len(expected) == 1789, 'inventory')
    check({r['file']: r['sha256'] for r in rows} == expected, 'kernel digests')
    check(sum(r['new'] for r in rows) == 5, 'new modules')
    replayed = {r['file']: r for r in rows if 'shared' in r}
    hinted = [r for r in rows if 'same_without_hint_as' in r]
    check(len(replayed) == 1705 and len(hinted) == 84 and len(replayed) + len(hinted) == len(rows), 'replayed modules')
    check(all(r['same_without_hint_as'] in replayed for r in hinted), 'modules with a hint')
    for name, total in (('shared', (25165, 26112)), ('barriers', (5702, 6074)), ('buffer', (26930, 28077))):
        check(all(0 <= r[name][0] <= r[name][1] for r in replayed.values()), name)
        check(tuple(map(sum, zip(*(r[name] for r in replayed.values())))) == total, name + ' coverage')
    check(sum(r['random_address_hit'] for r in replayed.values()) == 179, 'hits with random addresses')
    binaries = {r['sha256']: r['groups'] for r in replayed.values()}
    check(len(binaries) == 1293 and tuple(map(sum, zip(*binaries.values()))) == (21273, 21571), 'groups coverage')


def ci():
    runs = data('ci')
    check([(n, runs['workflows'][n]['passed']) for n in ('ci', 'validation', 'install')] == [('ci', 38), ('validation', 13), ('install', 7)], 'jobs')
    check(all(t['failed'] == 0 for w in runs['tests'].values() for t in w.values()), 'failed tests')
    tests = runs['tests']['ci']
    for system in ('ubuntu', 'macos'):
        t = tests['test (%s-latest)' % system]
        check((t['passed'], t['ignored'], t['skip_lines']) == (2131, 24, 319), 'unit tests')
    parts = [t['passed'] for n, t in tests.items() if 'lavapipe' in n]
    check(len(parts) == 10 and sum(parts) == 659, 'software Vulkan')
    one = runs['index_select']
    check((one['selections'], one['ties_at_the_threshold'], one['ties_at_the_last_place']) == (48, 40, 2), 'index_select')
    check([(x['dispatches'], x['words_different']) for x in runs['direct_kv']['cases']] == [(4, 0), (8, 0)], 'direct_kv')
    check(len(runs['backend_picked']['cases']) == 4 and
          all(x['equal_to_logit_path'] == x['equal_to_reference'] == x['steps'] == 10
              for x in runs['backend_picked']['cases']), 'token selection')


def starts():
    record = data('starts')
    groups = record['groups']
    check([g['users'] for g in groups] == [1, 2, 4, 8] and sum(g['starts'] for g in groups) == 6704
          and sum(g['switching'] for g in groups) == 124, 'start totals')
    over = [m['plan'] - m['taken'] for m in record['memory']]
    check(len(over) == 12 and min(over) == 184998560 and max(over) == 456552976, 'memory plans')
    check(all(m['plan'] == m['waited_for'] for m in record['memory']), 'memory waited for')


def interplay():
    runs = {name: (r['seed'], r['runs'], r['requests'], r['failures']) for name, r in data('interplay').items()}
    check(runs == {'standard': (0, 20000, 304605, 0), 'wider': (0, 20000, 426749, 0)}, 'interplay')


def assets(directory):
    records = data('assets')
    names = ['LICENSE', 'NOTICE', 'THIRD-PARTY-LICENSES.txt', 'moe', 'moe-bench', 'moe-kernel-cache-radeon-8060s-ee41e9c141ab.tar.xz']
    check(set(records) == set(names + ['SHA256SUMS']), 'release files')
    sums = ''.join('%s  %s\n' % (records[n]['sha256'], n) for n in sorted(names)).encode('ascii')
    digest = hashlib.sha256(sums).hexdigest()
    check(digest == '2c79cac5d77faeb1d3f5f5b0c0e9b7789e45ed0ce35ecf100294114c10d9948a'
          and records['SHA256SUMS'] == {'bytes': len(sums), 'sha256': digest}, 'release manifest')
    if directory is not None:
        check({p.name for p in directory.iterdir()} == set(records), 'other files in the directory')
        for name, record in records.items():
            path = directory / name
            check(path.is_file() and not path.is_symlink() and path.stat().st_size == record['bytes'], name)
            check(hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], name)
        print('All seven release files match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='also read the extracted kernel-cache directory')
    parser.add_argument('--assets', type=Path, help='also read the seven downloaded release files')
    args = parser.parse_args()
    ci()
    starts()
    interplay()
    kernels(args.cache)
    assets(args.assets)
    print('0.3.3: counts and module list agree.' + (' Cache bytes match.' if args.cache else ''))


if __name__ == '__main__':
    main()

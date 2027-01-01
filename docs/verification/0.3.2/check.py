#!/usr/bin/env python3
"""Check the published counts of 0.3.2 against one another and the module list. No network or GPU."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = 'e29a109f3287d00f55bb9ca3ce3fa5a2097c3c594ddd88a1f378a1a7bc6ada6d'


def data(name):
    return json.loads((HERE / (name + '.json')).read_text(encoding='utf-8'))


def check(ok, label):
    if not ok:
        raise SystemExit('Mismatch: ' + label)


def kernels(cache):
    keys = HERE.parents[2] / 'crates/moe-cli/src/radeon-8060s.keys'
    check(hashlib.sha256(keys.read_bytes()).hexdigest() == LIST, 'use the 0.3.2 tree')
    expected = {}
    for line in keys.read_text().splitlines()[1:]:
        name, size, digest = line.split()
        expected[name] = digest
        if cache:
            raw = (cache / name).read_bytes()
            check(len(raw) == int(size) and hashlib.sha256(raw).hexdigest() == digest, name)
    rows = data('kernels')
    check(len(rows) == len(expected) == 1784, 'inventory')
    check({r['file']: r['sha256'] for r in rows} == expected, 'kernel digests')
    check(sum(r['new'] for r in rows) == 114, 'new modules')
    replayed = {r['file']: r for r in rows if 'shared' in r}
    hinted = [r for r in rows if 'same_without_hint_as' in r]
    check(len(replayed) == 1700 and len(hinted) == 84 and len(replayed) + len(hinted) == len(rows), 'replayed modules')
    check(all(r['new'] and r['same_without_hint_as'] in replayed for r in hinted), 'modules with a hint')
    for name, total in (('shared', (24919, 25857)), ('barriers', (5602, 5974)), ('buffer', (26780, 27917))):
        check(all(0 <= r[name][0] <= r[name][1] for r in replayed.values()), name)
        check(tuple(map(sum, zip(*(r[name] for r in replayed.values())))) == total, name + ' coverage')
    check(sum(r['random_address_hit'] for r in replayed.values()) == 179, 'hits with random addresses')
    binaries = {r['sha256']: r['groups'] for r in replayed.values()}
    check(len(binaries) == 1288 and tuple(map(sum, zip(*binaries.values()))) == (21123, 21411), 'groups coverage')


def ci():
    runs = data('ci')
    check([(n, runs['workflows'][n]['passed']) for n in ('ci', 'validation')] == [('ci', 38), ('validation', 13)], 'jobs')
    check(all(t['failed'] == 0 for w in runs['tests'].values() for t in w.values()), 'failed tests')
    tests = runs['tests']['ci']
    for system in ('ubuntu', 'macos'):
        t = tests['test (%s-latest)' % system]
        check((t['passed'], t['ignored'], t['skip_lines']) == (2055, 24, 315), 'unit tests')
    parts = [t['passed'] for n, t in tests.items() if 'lavapipe' in n]
    check(len(parts) == 10 and sum(parts) == 652, 'software Vulkan')
    check([(x['dispatches'], x['words_different']) for x in runs['direct_kv']['cases']] == [(4, 0), (8, 0)], 'direct_kv')
    check(len(runs['backend_picked']['cases']) == 4 and
          all(x['equal_to_logit_path'] == x['equal_to_reference'] == x['steps'] == 10
              for x in runs['backend_picked']['cases']), 'token selection')


def starts():
    record = data('starts')
    groups = record['groups']
    check([g['users'] for g in groups] == [1, 2, 4, 8] and sum(g['starts'] for g in groups) == 6472
          and sum(g['switching'] for g in groups) == 124, 'start totals')
    over = [m['plan'] - m['taken'] for m in record['memory']]
    check(len(over) == 12 and min(over) == 184998560 and max(over) == 456552976, 'memory plans')
    check(all(m['plan'] == m['waited_for'] for m in record['memory']), 'memory waited for')


def interplay():
    runs = {name: (r['seed'], r['runs'], r['requests'], r['failures']) for name, r in data('interplay').items()}
    check(runs == {'standard': (0, 20000, 304605, 0), 'extended': (600000, 20000, 360574, 1)}, 'interplay')


def assets(directory):
    records = data('assets')
    names = ['LICENSE', 'NOTICE', 'THIRD-PARTY-LICENSES.txt', 'moe', 'moe-bench', 'moe-kernel-cache-radeon-8060s-3d2e94bfc803.tar.xz']
    check(set(records) == set(names + ['SHA256SUMS']), 'release files')
    sums = ''.join('%s  %s\n' % (records[n]['sha256'], n) for n in sorted(names)).encode('ascii')
    digest = hashlib.sha256(sums).hexdigest()
    check(digest == '8cc673c2c342a19df7e6cfe437948777dcd827bb39cd4b0398986ef8093fd1df'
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
    print('0.3.2: counts and module list agree.' + (' Cache bytes match.' if args.cache else ''))


if __name__ == '__main__':
    main()

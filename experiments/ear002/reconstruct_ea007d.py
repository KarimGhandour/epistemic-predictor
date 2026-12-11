"""Check a clean frozen-revision rerun against all archived scientific outputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007d_external import load, splits
from experiments.ear002.analyze_ea007d import read
from experiments.ear002.ea006d_shared import config
from experiments.ear002.ea007d_common import CONFIG, ROOT, meter, seed, start

STUDIES = ('investigation', 'tail', 'transfer', 'external')
FREEZE = '97ebe3a326afc277bbb938a211155dcc66701408'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compared(left, right):
    files = {
        p.relative_to(left) for name in STUDIES for p in (left/name).iterdir()
        if p.suffix in ('.json', '.npz') and p.name != 'resources.json'
    }
    rebuilt = {
        p.relative_to(right) for name in STUDIES for p in (right/name).iterdir()
        if p.suffix in ('.json', '.npz') and p.name != 'resources.json'
    }
    assert files == rebuilt
    checked = {}
    for path in sorted(files):
        originals, replicated = left/path, right/path
        if path.suffix == '.npz':
            with np.load(originals, allow_pickle=False) as a, np.load(replicated, allow_pickle=False) as b:
                assert a.files == b.files, path
                for name in a.files:
                    assert a[name].dtype == b[name].dtype and np.array_equal(a[name], b[name], equal_nan=True), (path, name)
        else:
            a, b = read(originals), read(replicated)
            for payload in (a, b):
                payload.pop('resources', None)
            assert a == b, path
        checked[path.as_posix()] = sha(originals)
    return checked


def investigate(base, options):
    log = read(base/'path_ledger.json')
    exact = read(base/'exact.json')
    methods = exact['methods']
    distinct, trajectories = 0, 0
    with np.load(base/'paired.npz', allow_pickle=False) as raw:
        for case, section in log.items():
            paths = raw[case+'_path']
            outcome = raw[case+'_outcomes']
            for i, method in enumerate(methods):
                collection = section[method]
                distinct += len(collection)
                trajectories += len(paths[i])
                assert paths[i].min() >= 0 and paths[i].max() < len(collection)
                for j, leaf in enumerate(collection):
                    state = leaf['initial']
                    acquired = 0
                    debit = 0.
                    for step in leaf['updates']:
                        assert step['before'] == state and step['permitted']
                        assert step['action'] in state['available']
                        debit += step['cost']
                        after = step['after']
                        assert after['budget'][0] == state['budget'][0] - 1
                        if step['action'] in ('think', 'expand'):
                            assert step['value'] is None
                        if step['action'] == 'calibrate':
                            acquired += 1
                        state = after
                    assert state == leaf['stop'] and abs(debit-leaf['cost']) < 1e-12
                    q = state['reported_risk']
                    approve = q <= state['threshold'] and options['success']-options['penalty']*q > options['fallback']
                    assert int(approve) == leaf['executed']
                    rows = outcome[i, paths[i] == j]
                    np.testing.assert_allclose(rows[:, 3], leaf['executed'])
                    np.testing.assert_allclose(rows[:, 4], debit, atol=1e-7)
                    np.testing.assert_allclose(rows[:, 5], len(leaf['updates']))
                    np.testing.assert_allclose(rows[:, 6], acquired)
    return {'distinct_ordered_paths': distinct, 'paired_path_mappings_checked': trajectories}


def allocation(base, cfg, path):
    judge, groups, _, prompt, labels, _ = load(path, cfg['external']['sha256'], cfg['external']['label_threshold'])
    external_seed = seed(cfg, 'prospective', 'calibration', 'external')
    divisions = splits(prompt, groups, external_seed)
    checked = 0
    with np.load(base/'external'/'fixed_split.npz', allow_pickle=False) as split:
        for panel, (train, dev, test) in divisions.items():
            np.testing.assert_array_equal(split[panel+'_train'], train)
            np.testing.assert_array_equal(split[panel+'_eval'], test)
            assert not np.intersect1d(prompt[train], prompt[dev]).size
            assert not np.intersect1d(prompt[train], prompt[test]).size
            assert set(split.files) == {f'{key}_{suffix}' for key in divisions
                                       for suffix in ('train', 'eval', 'prompt_cluster', 'group')}
    for i in range(cfg['prospective']['pairs']):
        meta = read(base/'transfer'/f'pair-{i}.json')
        assert meta['seed'] == seed(cfg, 'prospective', 'train', 'transfer', i)
        assert all(len(h) == 64 for h in meta['fitted_state'])
        for schedule in meta['drift_events'].values():
            events = schedule['checks']
            assert not schedule['externally_supplied_shift_tick']
            assert all(0 <= e['tick'] < cfg['prospective']['drift'] for e in events)
            assert list(e['tick'] for e in events) == sorted(e['tick'] for e in events)
        with np.load(base/'external'/f'pair-{i}.npz', allow_pickle=False) as ar:
            for j, (panel, (train, _, test)) in enumerate(divisions.items()):
                fit_seed = seed(cfg, 'prospective', 'train', 'external', i, 31*j)
                order = np.random.default_rng(fit_seed).permutation(train)
                assert ar[panel].shape[-1] == len(test)
                for k, budget in enumerate(cfg['external']['budgets']):
                    expected = np.sort(order[:max(1, round(budget*len(train)))])
                    revealed = ar[f'{panel}_reveal_{k}']
                    np.testing.assert_array_equal(revealed, expected)
                    assert not np.intersect1d(revealed, test).size
                    checked += 1
    return {'independent_transfer_fits': cfg['prospective']['pairs'], 'external_nested_label_sets_checked': checked,
            'external_rows_checked': len(labels), 'external_judge_columns': judge.shape[1]}


def run(root, rebuilt, settings, data):
    started = start()
    source, trial = (p/'prospective' for p in (root, rebuilt))
    cfg = config(settings)
    files = compared(source, trial)
    for name in STUDIES:
        protocol = read(source/name/'protocol.json')
        assert protocol['configuration'] == cfg and protocol['implementation_revision'] == FREEZE
    assert (source/'statistics.json').read_bytes() == (trial/'statistics.json').read_bytes()
    result = {'frozen_implementation': FREEZE, 'config_file_sha256': sha(settings), 'data_sha256': sha(data),
              'statistics_sha256': sha(source/'statistics.json'), 'archives_and_design_records': files,
              'chronology': investigate(source/'investigation', cfg['investigation']),
              'allocation': allocation(source, cfg, data),
              'scope': 'Same code and dataset in a clean worktree. Timing and memory are measured separately.'}
    atomic_write_json(root/'reconstruction.json', result)
    meter(root/'reconstruction', started)
    print(f"Matched {len(files)} raw archives and design records, full statistics and path chronology")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--rebuilt', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.rebuilt, args.config, args.dataset)


if __name__ == '__main__':
    main()

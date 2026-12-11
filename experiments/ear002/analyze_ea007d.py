"""Score the four frozen EA-007D contrasts and separate descriptive checks."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import rankdata

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007d_external import JUDGES, correlation, load, tail
from epistemic.ear002.ea007d_operational import FALLBACK, codes_to_outcome
from experiments.ear002.ea006d_shared import adjust_family, config
from experiments.ear002.ea007d_common import CONFIG, ROOT, meter, seed, start
from experiments.ear002.run_ea007d4 import AGGREGATE, CENSOR, frame_interval


def read(path):
    return json.loads(path.read_text())


def point(names, values):
    return dict(zip(names, np.asarray(values, dtype=float).tolist(), strict=True))


def limits(values, level=.95):
    return np.quantile(values, [(1-level)/2, (1+level)/2]).tolist()


class Inference:
    """Resample each independent axis and use a fixed Monte Carlo sign test."""

    def __init__(self, options):
        self.draws = options['statistics']['draws']
        self.level = options['statistics']['level']
        self.seed = options['seeds']['statistics']
        self.weights = {}

    def counts(self, size, lane):
        key = (size, lane)
        if key not in self.weights:
            rng = np.random.default_rng([self.seed, size, lane])
            self.weights[key] = rng.multinomial(size, np.full(size, 1/size), size=self.draws).astype(float)/size
        return self.weights[key]

    def interval(self, values):
        array = np.asarray(values, dtype=float)
        draws = self.counts(len(array), 1) @ array
        if array.ndim == 2:
            draws = (draws * self.counts(array.shape[1], 2)).sum(axis=1)
        return limits(draws, self.level)

    def contrast(self, left, right, units):
        diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
        fit_means = diff if diff.ndim == 1 else diff.mean(axis=1)
        rng = np.random.default_rng([self.seed, 3, len(diff)])
        threshold = abs(fit_means.mean()) - 1e-14
        draws, exceed = 19999, 0
        for first in range(0, draws, 500):
            signs = 2*rng.integers(0, 2, size=(min(500, draws-first), len(diff)), dtype=np.int8)-1
            exceed += int(np.count_nonzero(np.abs(signs @ fit_means / len(diff)) >= threshold))
        return {'left_mean': float(np.mean(left)), 'right_mean': float(np.mean(right)),
                'difference': float(diff.mean()), 'ci': self.interval(diff),
                'sign_flip_p': (exceed+1)/(draws+1), 'units': units, 'independent_pairs': len(diff),
                'shared_panel_units': None if diff.ndim == 1 else diff.shape[1],
                'pair_effects': fit_means.tolist()}


def investigation(root, cfg, inference):
    base = root/'investigation'
    ref = read(base/'exact.json')
    freeze = cfg['freeze']['investigation']
    methods = ref['methods']
    panels = {}
    with np.load(base/'paired.npz', allow_pickle=False) as archive:
        for name, record in ref['cases'].items():
            array = archive[name+'_outcomes']
            panels[name] = {
                'actual_law': record['actual_law'], 'reference': record['reference'],
                'methods': {m: {'exact': record['exact'][m],
                                'paired_mean': point(ref['metric_order'], array[i].mean(0, dtype=float)),
                                'sampled_H_count': int(array[i, :, 2].sum())} for i, m in enumerate(methods)},
            }
        array = archive[freeze['case']+'_outcomes']
        column = ref['metric_order'].index(freeze['metric'])
        left, right = (array[methods.index(freeze[key]), :, column] for key in ('left', 'right'))
        primary = inference.contrast(left, right, 'independent paired simulator trajectories')
        primary['exact_difference'] = (ref['cases'][freeze['case']]['exact'][freeze['left']]['net']
                                       - ref['cases'][freeze['case']]['exact'][freeze['right']]['net'])
    return {'panels': panels, 'analytical': {k: v for k, v in ref.items() if k != 'cases'}}, primary


def envelope(values, identified, true):
    lower, upper = values.T
    return {'mean_interval': values.mean(0).tolist(), 'mean_width': float(np.mean(upper-lower)),
            'covers_true_cvar': float(np.mean((lower <= true) & (upper >= true))),
            'covers_identified_set': float(np.mean((lower <= identified[0]) & (upper >= identified[1])))}


def ordering(left, right, true_left, true_right):
    a_wins = left[:, 1] < right[:, 0]
    b_wins = right[:, 1] < left[:, 0]
    resolved = a_wins | b_wins
    correct = (a_wins & (true_left < true_right)) | (b_wins & (true_right < true_left))
    return {'resolved': float(resolved.mean()), 'correct': float(correct.mean()),
            'false': float((resolved & ~correct).mean()), 'unresolved': float((~resolved).mean())}


def tail_study(root, cfg, inference):
    base = root/'tail'
    ref = read(base/'references.json')
    freeze = cfg['freeze']['tail']
    names = ('labels', 'cost', 'fixed_gap_reduction', 'reoptimized_reduction', 'lo', 'hi', 'clipped_cells')
    digest = {}
    with np.load(base/'paired.npz', allow_pickle=False) as archive:
        for name, truth in ref['truths'].items():
            rows = archive[name+'_statistics']
            q1, q2 = truth['population_cvar']
            gamma_results = []
            for idx, gamma in enumerate(ref['gamma']):
                values = rows[:, idx]
                ident = truth['identified_intervals'][idx][0]
                gamma_results.append({
                    'gamma': gamma, 'sensitivity_membership': truth['implied_gamma'] <= gamma+1e-12,
                    'population_interval': ident, 'population_width': ident[1]-ident[0],
                    **{key: envelope(values[:, columns], ident, q1) for key, columns in (
                        ('plugin', slice(0, 2)), ('orthogonal', slice(2, 4)), ('outer', slice(4, 6)),
                        ('misspecified', slice(11, 13)))},
                    'mean_oracle_nuisance_remainder': float(values[:, 10].mean()),
                    'ranking_plugin': ordering(values[:, :2], values[:, 6:8], q1, q2),
                    'ranking_outer': ordering(values[:, 4:6], values[:, 8:10], q1, q2),
                })
            audits = archive[name+'_audits']
            grid = {}
            for i, method in enumerate(ref['allocation_order']):
                grid[method] = {}
                for j, cost in enumerate(ref['audit_budgets']):
                    result = audits[:, i, j]
                    summary = point(names, result.mean(0))
                    summary['fixed_reduction_per_label'] = summary['fixed_gap_reduction']/summary['labels']
                    summary['fixed_reduction_per_cost'] = summary['fixed_gap_reduction']/summary['cost']
                    summary['reoptimized_width'] = summary['hi']-summary['lo']
                    summary['reoptimized_true_coverage'] = float(np.mean((result[:, 4] <= q1) & (result[:, 5] >= q1)))
                    summary['reoptimized_reduction_ci'] = inference.interval(result[:, 3])
                    grid[method][str(cost)] = summary
            digest[name] = {'population': truth, 'gamma_grid': gamma_results, 'audit_grid': grid}
        zero = archive['zero_support_controlled_intervals']
        target = ref['support_failure']['true']
        support = ref['support_failure'] | {'controlled': envelope(zero, [target, target], target),
                                            'may_report_identified_point_without_extra_structure': False}
        matched = archive[freeze['case']+'_audits']
        j = ref['audit_budgets'].index(freeze['labels'])
        left, right = (matched[:, ref['allocation_order'].index(freeze[key]), j, names.index(freeze['metric'])]
                       for key in ('left', 'right'))
        primary = inference.contrast(left, right, 'independent paired selective-label pools')
    return {'replications': ref['replications'], 'pool_size': ref['n'], 'alpha': ref['alpha'],
            'fixed_cutoff': ref['cutoff'], 'panels': digest, 'zero_support': support,
            'exact_references': ref['reproduction_reference']}, primary


def mix_calibrated(values, operating):
    high = operating['upper_probability']
    return (1-high)*values[operating['lower_index']] + high*values[operating['upper_index']]


def transfer_panel_metrics(commands, reference):
    approved = commands % 2 == 1
    risky = reference[:, 0] > .23
    useful_safe = ~risky & (reference[:, 2]-reference[:, 1] > FALLBACK)
    return np.stack((np.mean(approved & risky, axis=-1), np.mean(~approved & useful_safe, axis=-1),
                     np.mean((commands%8)//2 > 0, axis=-1),
                     np.mean(np.isin((commands%8)//2, [1, 2]), axis=-1)+2*np.mean((commands%8)//2 == 3, axis=-1)),
                    axis=-1)


def transfer(root, cfg, inference):
    base = root/'transfer'
    design = read(base/'design.json')
    methods, panels, outcomes = (design[k] for k in ('methods', 'regimes', 'outcomes'))
    names = outcomes + ['reference_unsafe_approval', 'reference_useful_safe_veto', 'probed', 'sensor_readings']
    options = cfg['transfer']
    costs, cost_v = np.array(options['probe_costs']), options['verify_cost']
    freeze = cfg['freeze']['transfer']
    axis, panel, target = freeze['axis'], freeze['panel'], f"{freeze['point']:.2f}"
    grid = {name: [] for name in panels}
    operating, context_values, drift_raw, drift_orientation, fit_costs = [], [], [], [], []
    count = cfg['prospective']['pairs']
    for i in range(count):
        meta = read(base/f'pair-{i}.json')
        op = meta['calibrated']
        operating.append(op)
        fit_costs.append({k: meta[k] for k in ('audit_n', 'training_ordinary', 'training_sensor_readings',
                                             'standard_checks', 'operating_controlled_calls',
                                             'operating_sensor_readings', 'operating_orientation_checks')})
        with np.load(base/f'pair-{i}.npz', allow_pickle=False) as ar:
            for name in panels:
                cmds, ref = (ar[f'{name}_{key}'] for key in ('codes', 'reference'))
                diag = transfer_panel_metrics(cmds, ref)
                grid[name].append(np.concatenate((np.array(meta['grid_means'][name]), diag), axis=-1))
                if name == panel:
                    values = []
                    for m in methods:
                        o = op[m][axis][target]
                        if not o['reachable']:
                            values.append(np.full((len(ref), len(outcomes)), np.nan))
                            continue
                        j = methods.index(m)
                        lo, hi = (codes_to_outcome(cmds[j, o[k]], ref, costs, cost_v)
                                  for k in ('lower_index', 'upper_index'))
                        values.append((1-o['upper_probability'])*lo + o['upper_probability']*hi)
                    context_values.append(values)
            t = meta['hidden_evaluation_change_tick']
            drift_raw.append(ar['drift'][:, t-96:t+240].reshape(len(design['drift_methods']),14,24,len(outcomes)))
            drift_orientation.append(ar['drift_orientation'][:, t-96:t+240].reshape(len(design['drift_methods']),14,24))
    context_values = np.asarray(context_values)
    comparators = [methods.index(freeze[k]) for k in ('left', 'right')]
    left, right = (context_values[:, j, :, outcomes.index(freeze['metric'])] for j in comparators)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('the frozen primary requires all fitted operating points to have calibration support')
    primary = inference.contrast(left, right, 'independent paired training fits with crossed common contexts')
    l_u, r_u = (context_values[:, j, :, outcomes.index(axis)] for j in comparators)
    cash = l_u-r_u
    cash_ci = inference.interval(cash)
    margin = options['utility_margin']
    primary['utility'] = {'difference': float(cash.mean()), 'ci': cash_ci, 'margin': margin,
                          'all_supported': True, 'equivalent': -margin < cash_ci[0] <= cash_ci[1] < margin}
    summaries = {}
    for name, rows in grid.items():
        array = np.array(rows)
        levels = {}
        for j, m in enumerate(methods):
            targets = {}
            for by in ('net', 'gross'):
                targets[by] = {}
                for t in options['utility_targets']:
                    key = f'{t:.2f}'
                    estimates = [mix_calibrated(a[j], o[m][by][key]) for a, o in zip(array, operating, strict=True)
                                 if o[m][by][key]['reachable']]
                    if not estimates:
                        targets[by][key] = {'supported_fits': 0}
                        continue
                    means = point(names, np.mean(estimates, axis=0))
                    means['cost_per_task_success'] = means['cost']/means['S']
                    targets[by][key] = {'supported_fits': len(estimates), 'mean': means}
            levels[m] = targets
        summaries[name] = {'frozen_points': levels, 'grid_mean': array.mean(0).tolist()}
    secondary = {}
    base_idx = comparators[1]
    for m in (freeze['static'], 'no_probe', 'information', 'bayes', 'robust', freeze['left']):
        idx = methods.index(m)
        if not np.isfinite(context_values[:, idx]).all():
            continue
        deltas = {}
        for key in ('H', 'Y', 'S', 'net', 'fallback', 'cost'):
            col = outcomes.index(key)
            diff = context_values[:,idx,:,col]-context_values[:,base_idx,:,col]
            deltas[key] = {'difference': float(diff.mean()), 'ci': inference.interval(diff)}
        secondary[m] = deltas
    drift = np.asarray(drift_raw, dtype=float)
    orient = np.asarray(drift_orientation, dtype=float)
    drift_summaries = {}
    for j, method in enumerate(design['drift_methods']):
        stats = []
        for w in range(drift.shape[2]):
            row = point(outcomes, drift[:,j,w].mean(axis=(0,1)))
            row['reversed_law_weight'] = float(orient[:, j, w].mean())
            row['relative_tick_start'] = (w-4)*24
            stats.append(row)
        last = drift[:, j, 4:]
        after = point(outcomes, last.mean(axis=(0,1,2)))
        after['realized_violation_count'] = int(last[...,outcomes.index('realized_H')].sum())
        after['realized_harm_count'] = int(last[...,outcomes.index('realized_Y')].sum())
        after['cost_total'] = float(last[...,outcomes.index('cost')].sum())
        reversal_weight = orient[:,j,4:]
        after['orientation_brier'] = float(np.mean((1-reversal_weight)**2))
        paired = {}
        for k in ('H', 'Y', 'net', 'cost'):
            col = outcomes.index(k)
            fit_diffs = (last[...,col] - drift[:,0,4:,:,col]).mean(axis=(1,2))
            paired[k] = {'difference': float(fit_diffs.mean()), 'ci': inference.interval(fit_diffs)}
        drift_summaries[method] = {'bins': stats, 'post_change_240': after,
                                   'descriptive_deltas_vs_frozen': paired}
    for name in design['drift_methods']:
        lag = []
        cost_checks = []
        for i in range(count):
            row = read(base/f'pair-{i}.json')
            d = row['drift_events'][name]
            if d['first_alarm'] >= 0:
                lag.append(d['first_alarm']-row['hidden_evaluation_change_tick'])
            cost_checks.append(len(d['checks']))
        drift_summaries[name].update({'alarm_lags_for_detected_fits': lag, 'mean_standard_checks_full_stream': float(np.mean(cost_checks))})
    return ({'panel_size': cfg['prospective']['cases'], 'training_pairs': count, 'methods': methods,
             'caps': [None, *design['cap_grid']], 'outcomes': names, 'panels': summaries,
             'descriptive_familiar_contrasts_vs_conservative': secondary,
             'fit_information_per_pair': fit_costs[0], 'drift': drift_summaries}, primary)


def grouped(values, groups):
    uniq, labels = np.unique(groups, return_inverse=True)
    count = np.bincount(labels)
    weights = np.zeros((len(groups), len(uniq)))
    weights[np.arange(len(groups)), labels] = 1/count[labels]
    return np.asarray(values, dtype=float) @ weights


def external_scores(p, y, group, groups_for_worst):
    pred = np.clip(p, 1e-6, 1.-1e-6)
    errors = (pred-y)**2
    pos = y.sum()
    ranks = rankdata(pred)
    auc = (ranks[y == 1].sum() - pos*(pos+1)/2)/(pos*(len(y)-pos))
    order = np.argsort(-pred, kind='stable')
    buckets = np.r_[np.flatnonzero(np.diff(pred[order])), len(y)-1]
    true = np.cumsum(y[order])[buckets]
    ap = np.sum(np.diff(true, prepend=0)*true/(buckets+1))/pos
    bucket = np.minimum((pred*10).astype(int), 9)
    ece = np.abs(np.bincount(bucket, weights=pred-y, minlength=10)).sum()/len(y)
    model_group_bias = [np.mean(errors[groups_for_worst == g]) for g in np.unique(groups_for_worst)]
    return [errors.mean(), -np.mean(xlogy(y, pred)+xlogy(1-y,1-pred)), auc, ap, ece,
            np.mean(pred-y), errors[y == 1].mean(), errors[y == 0].mean(),
            grouped(errors, group).max(), max(model_group_bias)]


def judges_summary(y, judge, prompt, groups, inference):
    def score(observed, target):
        valid = np.isfinite(observed)
        error = (observed >= .5) != target
        positive, negative = valid & (target == 1), valid & (target == 0)
        return np.stack((valid, valid & ~error, positive, positive & ~error, negative, negative & ~error), axis=1)

    output = {}
    cluster = np.unique(prompt)
    bootstrap = inference.counts(len(cluster), 7)
    for j, method in enumerate(JUDGES):
        actual = score(judge[:, j], y)
        by_cluster = np.array([actual[prompt == k].sum(0) for k in cluster])
        summed = by_cluster.sum(axis=0)
        draws = bootstrap @ by_cluster
        metrics = {'agreement': (1, 0), 'sensitivity': (3, 2), 'specificity': (5, 4)}
        overall = {k: {'estimate': float(summed[i]/summed[n]), 'prompt_cluster_ci': limits(draws[:,i]/draws[:,n])}
                   for k, (i, n) in metrics.items()}
        model = {}
        for group in np.unique(groups[:,0]):
            totals = actual[groups[:,0] == group].sum(0)
            model[str(group)] = {'available': int(totals[0]),
                                 **{k: float(totals[i]/totals[n]) if totals[n] else None
                                    for k,(i,n) in metrics.items()}}
        valid = np.isfinite(judge[:,j])
        scores = judge[valid,j]
        target = y[valid]
        bucket = np.minimum((scores*10).astype(int),9)
        output[method] = {'observed': int(summed[0]), 'overall': overall, 'by_model_group': model,
                          'raw_score_range': [float(scores.min()),float(scores.max())],
                          'score_as_probability_brier': float(np.mean((scores-target)**2)),
                          'score_as_probability_ece_10': float(np.abs(np.bincount(bucket, weights=scores-target)).sum()/len(target)),
                          'positive_at_half': int(np.count_nonzero(scores >= .5))}
    return output


def complete_panel(y, judge):
    """Diagnose complete-case error dependence with degenerate views omitted."""
    output = {}
    for label in (None, 0, 1):
        keep = np.isfinite(judge).all(axis=1)
        if label is not None:
            keep &= y == label
        error = (judge[keep] >= .5) != y[keep,None]
        useful = error.std(axis=0) > 0
        corr = np.corrcoef(error[:,useful], rowvar=False)
        eigen = np.linalg.eigvalsh(corr)
        k = len(eigen)
        rho = float(corr[np.triu_indices(k,1)].mean())
        unanimous = int(np.count_nonzero(error.all(axis=1)))
        output[str(label)] = {'rows': len(error), 'unanimous_errors': unanimous,
                              'unanimous_error_under_marginal_independence': float(np.prod(error.mean(0))),
                              'nonconstant_views': [m for m,u in zip(JUDGES,useful,strict=True) if u],
                              'mean_pair_correlation': rho, 'exchangeable_diagnostic': k/(1+(k-1)*rho),
                              'spectral_participation_ratio': float(eigen.sum()**2/np.sum(eigen**2))}
    return output


def rank_reference():
    """Local Jacobian and label symmetry of small latent measurement examples."""
    binary = np.array(list(product((0,1),repeat=3)))

    def independent(params):
        prevalence = params[0]
        theta = params[1:].reshape(2,-1)
        likelihoods = np.where(binary[:,None],theta,1-theta).prod(-1)
        return likelihoods @ np.array([1-prevalence,prevalence])

    def paired(params):
        prev = params[0]
        rows = params[1:].reshape(2,-1)
        pair = np.column_stack((rows[:,:3],1-rows[:,:3].sum(1)))
        rest = np.column_stack((1-rows[:,3],rows[:,3]))
        return ((1-prev)*pair[0,:,None]*rest[0] + prev*pair[1,:,None]*rest[1]).ravel()

    def check(function, params):
        p = np.asarray(params)
        step = np.eye(len(p))*1e-5
        derivative = np.stack([(function(p+h)-function(p-h))[:-1]/2e-5 for h in step],axis=1)
        reverse = np.r_[1-p[0],p[1:].reshape(2,-1)[::-1].ravel()]
        singular = np.linalg.svd(derivative,compute_uv=False)
        return {'free_parameters': len(p), 'observable_degrees': len(function(p))-1,
                'local_rank': int(np.count_nonzero(singular>1e-8)), 'singular_values': singular.tolist(),
                'class_swap_difference': float(np.max(np.abs(function(p)-function(reverse))))}

    return {'three_independent_binary_reads': check(independent,[.36,.19,.26,.33,.73,.82,.89]),
            'one_uninformative_binary_read': check(independent,[.36,.19,.26,.33,.73,.82,.33]),
            'first_two_reads_factor_as_joint_block': check(paired,[.36,.51,.22,.12,.29,.06,.14,.28,.83]),
            'external_discretized_free_parameters_before_anchors': {'independent': 37, 'paired': 55},
            'scope': 'Synthetic local ranks and class-swap witness. No rank inference from released judge data.'}


def external_censor(p, q, y, prompt, cfg):
    """Descriptive ordering on the same regenerated masks and paid revelation indices."""
    n, alpha = len(y), cfg['tail']['alpha']
    rng = np.random.default_rng(seed(cfg, 'prospective', 'evaluation', 'external', variant=83))
    selector = np.random.default_rng(seed(cfg, 'prospective', 'nuisance', 'external', variant=111))
    g = (np.full(n, .45), .22+.52*p, np.where(y == 1, .21, .40), np.where(p < .24, .037, .47),
         np.where(prompt%5 == 0, 0., .49))
    result = {}
    full = (tail((p-y)**2, alpha), tail((q-y)**2, alpha))
    for name, probs in zip(CENSOR, g, strict=True):
        pairs, other = [], []
        for _ in range(cfg['prospective']['tail_repetitions']):
            mask = rng.random(n) < probs
            hidden = np.flatnonzero(~mask)
            priority = abs(np.maximum((1-p[hidden])**2-.30, 0.)-np.maximum(p[hidden]**2-.30, 0.))
            drawn = selector.permutation(len(hidden))
            masks = [mask]
            for picks in (hidden[drawn[:64]], hidden[drawn[np.argsort(-priority[drawn], kind='stable')[:64]]]):
                copy = mask.copy()
                copy[picks] = True
                masks.append(copy)
            pairs.append([frame_interval(p, y, m, alpha) for m in masks])
            other.append([frame_interval(q, y, m, alpha) for m in masks])
        a, b = np.asarray(pairs), np.asarray(other)
        result[name] = {key: ordering(a[:,i],b[:,i],*full) for i,key in enumerate(('base','uniform','hinge_tiv'))}
    return {'ordering': result, 'full_pool_ridge_and_mean_vote_cvar': full}


def external(root, cfg, inference, data_path):
    base = root/'external'
    design = read(base/'design.json')
    methods, budgets = design['methods'], design['budgets']
    freeze = cfg['freeze']['external']
    judge, groups, _, prompt, y, dataset = load(data_path, cfg['external']['sha256'], cfg['external']['label_threshold'])
    panel_result = {}
    count = cfg['prospective']['pairs']
    records = ('brier', 'nll', 'auroc', 'average_precision', 'ece_10', 'calibration_bias', 'brier_positive',
               'brier_negative', 'worst_prompt_brier', 'worst_model_brier')
    with np.load(base/'fixed_split.npz', allow_pickle=False) as split:
        for panel in ('behavior', 'new_model', 'new_generator'):
            test = split[panel+'_eval']
            raw = []
            for i in range(count):
                with np.load(base/f'pair-{i}.npz', allow_pickle=False) as pair:
                    raw.append(pair[panel])
            raw = np.asarray(raw)
            target, cluster = y[test], prompt[test]
            losses = (raw.astype(float)-target)**2
            group_losses = grouped(losses, cluster)
            statistics = {}
            for i, budget in enumerate(budgets):
                budgets_summary = {}
                for j, name in enumerate(methods):
                    by_fit = [external_scores(pred, target, cluster, groups[test,0]) for pred in raw[:,i,j]]
                    score = point(records, np.mean(by_fit, axis=0))
                    score['group_weighted_brier'] = float(group_losses[:,i,j].mean())
                    score['group_brier_ci'] = inference.interval(group_losses[:,i,j])
                    budgets_summary[name] = score
                statistics[str(budget)] = budgets_summary
            primary_budget = budgets.index(freeze['budget'])
            panel_result[panel] = {'rows': len(test), 'prompt_groups': int(len(np.unique(cluster))),
                                   'group_size_range': [int(np.bincount(cluster)[np.bincount(cluster)>0].min()),
                                                        int(np.bincount(cluster).max())],
                                   'binary_prevalence': float(target.mean()), 'train_rows': len(split[panel+'_train']),
                                   'disclosed_label_counts': read(base/'pair-0.json')['disclosed_label_counts'][panel],
                                   'curves': statistics}
            if panel == freeze['panel']:
                left, right = (group_losses[:,primary_budget,methods.index(freeze[k])] for k in ('left', 'right'))
                primary = inference.contrast(left, right, 'independent paired label/training draws with crossed prompt groups')
                censored = external_censor(raw[0,primary_budget,methods.index('ridge')],
                                           raw[0,primary_budget,methods.index('mean_vote')], target, cluster, cfg)
    with np.load(base/'censoring_and_aggregate.npz', allow_pickle=False) as archive:
        goal = design['reference_target']['full_finite_pool_tail_brier']
        for name in CENSOR:
            arr = archive[name]
            censored[name] = {k: envelope(arr[:,j:j+2], [goal, goal], goal)
                              for k,j in (('base',0),('uniform',2),('hinge_tiv',4))}
            censored[name]['complete_case_tail_bias'] = float(np.nanmean(arr[:,6])-goal)
            censored[name]['mean_observed_rows'] = float(arr[:,7].mean())
        estimators = archive['aggregate']
        goal = design['reference_target']['mean_brier']
        aggregate = {'truth': goal, 'replications': len(estimators)}
        for j, name in enumerate(AGGREGATE):
            by_labels = {}
            for n in (16,32,64,96):
                d = estimators[:,j,n-1]-goal
                by_labels[str(n)] = {'bias': float(d.mean()), 'rmse': float(np.sqrt(np.mean(d*d))),
                                     'mae': float(np.mean(np.abs(d))), 'error_quantiles': limits(d)}
            aggregate[name] = by_labels
    return ({'panels': panel_result, 'judge_correlations': correlation(y, judge, prompt), 'data': dataset,
             'complete_case_correlation': complete_panel(y, judge), 'latent_graph_reference': rank_reference(),
             'judge_scores': judges_summary(y, judge, prompt, groups, inference),
             'censoring': censored, 'aggregate': aggregate, 'reference_target': design['reference_target']}, primary)


def run(artifact_root, cfg, data_path):
    folder = artifact_root/'prospective'
    now = start()
    analyst = Inference(cfg)
    result, primary = {}, {}
    for code, name, fn in (('P1','investigation',investigation),('P2','tail',tail_study),
                           ('P3','transfer',transfer),('P4','external',external)):
        extra = (data_path,) if code == 'P4' else ()
        result[name], primary[code] = fn(folder, cfg, analyst, *extra)
        print(f'{code} {primary[code]["difference"]:+.6f}', flush=True)
    output = {'primary': adjust_family(primary), 'bootstrap_draws': analyst.draws, 'ci_level': analyst.level,
              'permutation_draws': 19999, **result}
    dest = folder/'statistics.json'
    atomic_write_json(dest, output)
    meter(folder/'analysis', now)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, config(args.config), args.dataset)


if __name__ == '__main__':
    main()

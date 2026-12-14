"""Summarize exhaustive semantic-view subsets on a fixed 12-view geometry.

Each input IoU is a scene mean in [0, 1]. The prefix percentile is the
empirical CDF at the original prefix times 100. All other score columns and
fractions stay on the original scale. Nested edges share views and scenes,
so their counts describe a finite collection, not independent trials.
"""
import argparse
import csv
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, pstdev


ROOT = Path(__file__).resolve().parents[1] / 'results' / 'stage2'
METHODS = ('visibility', 'confidence')
FULL = tuple(range(12))
EXPECTED = {n: set(combinations(FULL, n)) for n in (3, 6, 12)}
EPS = 1e-7


def read_subsets(stream, source):
    rows = csv.DictReader(stream)
    required = {'method', 'n', 'subset', 'iou'}
    if not required.issubset(rows.fieldnames or ()):
        raise ValueError(f'{source}: expected columns {sorted(required)}')
    groups = {(m, n): {} for m in METHODS for n in EXPECTED}
    for row in rows:
        key = f'{source}:{rows.line_num}'
        try:
            method, n = row['method'], int(row['n'])
            subset = tuple(map(int, (row['subset'] or '').split()))
            score = float(row['iou'])
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{key}: invalid row {row}') from exc
        if (method, n) not in groups or subset not in EXPECTED[n]:
            raise ValueError(f'{key}: invalid method, n or sorted subset {row}')
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f'{key}: invalid IoU {score}')
        scores = groups[method, n]
        if subset in scores:
            raise ValueError(f'{key}: duplicate {method} {subset}')
        scores[subset] = score
    for (method, n), scores in groups.items():
        missing = EXPECTED[n].difference(scores)
        if missing:
            raise ValueError(f'{source}: {method} n={n} missing {len(missing)} '
                             f'subsets, first is {min(missing)}')
    return groups


def summarize(scene, groups):
    summary, nested = [], []
    for method in METHODS:
        full = groups[method, 12][FULL]
        for n in EXPECTED:
            scores = groups[method, n]
            values = sorted(scores.values())
            count = len(values)
            prefix = scores[FULL[:n]]
            mean = fmean(values)

            def percentile(p):
                # Linear interpolation at (count - 1) * p / 100.
                i, r = divmod((count - 1) * p, 100)
                return values[i] + (values[i + 1] - values[i]) * r / 100 if r else values[i]

            summary.append(dict(
                scene=scene, method=method, n=n, count=count,
                mean=mean, std=pstdev(values), p10=percentile(10),
                p50=percentile(50), p90=percentile(90), min=values[0], max=values[-1],
                prefix_iou=prefix, prefix_percentile=100 * sum(v <= prefix for v in values) / count,
                full_iou=full, mean_minus_full=mean - full,
                frac_above_full=sum(v > full for v in values) / count,
            ))

        for a, b in ((3, 6), (6, 12)):
            smaller = groups[method, a]
            deltas = [score - smaller[child]
                      for parent, score in groups[method, b].items()
                      for child in combinations(parent, a)]
            improved = sum(d > EPS for d in deltas)
            regressed = sum(d < -EPS for d in deltas)
            nested.append(dict(
                scene=scene, method=method, n_from=a, n_to=b, count=len(deltas),
                improved=improved, tied=len(deltas) - improved - regressed,
                regressed=regressed, mean_delta=fmean(deltas),
            ))
    return summary, nested


def report(root):
    inputs = sorted(root.glob('*/subsets.csv'))
    if not inputs:
        raise FileNotFoundError(f'No scene inputs under {root}/*/subsets.csv')
    summary, nested = [], []
    for path in inputs:
        with path.open(newline='') as stream:
            groups = read_subsets(stream, path)
        rows, edges = summarize(path.parent.name, groups)
        summary.extend(rows)
        nested.extend(edges)
    for filename, rows in [('subset_summary.csv', summary), ('nested.csv', nested)]:
        with (root / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f'{root / filename} ({len(rows)} rows)')


def self_test():
    """Use in-memory inputs with analytically known counts and CDF ties."""
    data = ['method,n,subset,iou']
    for n in (3, 6, 12):
        for subset in combinations(FULL, n):
            label = ' '.join(map(str, subset))
            data.append(f'visibility,{n},{label},{0.4 if n == 3 else 0.5}')
            data.append(f'confidence,{n},{label},{0.2 if 0 in subset else 0.8}')
    groups = read_subsets(data, 'synthetic')
    summary, nested = summarize('synthetic', groups)
    assert len(summary) == 6 and len(nested) == 4
    assert [r['count'] for r in summary] == [220, 924, 1] * 2
    assert [r['count'] for r in nested] == [18480, 924] * 2
    assert nested[0]['improved'] == 18480 and nested[1]['tied'] == 924
    assert nested[2]['regressed'] == 4620 and nested[3]['regressed'] == 462
    assert isclose(nested[2]['mean_delta'], -0.15)
    row = summary[3]
    assert isclose(row['mean'], 0.65) and row['frac_above_full'] == 0.75
    assert row['prefix_percentile'] == 25 and summary[5]['prefix_percentile'] == 100
    assert [row[k] for k in ('p10', 'p50', 'p90')] == [0.2, 0.8, 0.8]
    groups['visibility', 12][FULL] = 0.5 + EPS / 2
    assert summarize('synthetic', groups)[1][1]['tied'] == 924
    for bad in [data[:-1], data + [data[-1]], [data[0], 'visibility,3,1 0 2,0.3', *data[2:]],
                [data[0], 'visibility,3,0 1 2,nan', *data[2:]]]:
        try:
            read_subsets(bad, 'invalid')
        except ValueError:
            continue
        raise AssertionError('Accepted a malformed subset table')
    print('Synthetic subset tests passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report(args.root)

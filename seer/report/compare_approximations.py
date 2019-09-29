import os
import argparse

import pandas as pd
import numpy as np
from tqdm import tqdm
from statistics import harmonic_mean

from ..explanation_construction.explanation_generation import get_target_explanations
from ..explanation_construction.evaluate import coverage_ratio


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', '--optimal', type=str)
    parser.add_argument('-greedy', '--greedy', type=str)
    parser.add_argument('-heuristic', '--heuristic', type=str)
    parser.add_argument('-t', '--target', type=str, default='dist/test.csv',
                        help='target file path')
    parser.add_argument('-c', '--candidates', type=str, help='Candidates ids')
    parser.add_argument('-o', '--out', default='result/approximation.csv')
    args = parser.parse_args()
    print('')
    return args


def export_comparisons(args):
    target = get_target_explanations(args.target, args.candidates)

    optimal_df = pd.read_csv(args.optimal)
    greedy_df = pd.read_csv(args.greedy)
    heuristic_df = pd.read_csv(args.heuristic)

    optimal_df = optimal_df[optimal_df['sentences'].notnull()]
    n_solution = len(optimal_df)
    n_optimal = len(optimal_df[optimal_df['solve time'] < 100])

    greedy_df = greedy_df[greedy_df['sentences'].notnull()]
    heuristic_df = heuristic_df[heuristic_df['sentences'].notnull()]

    reported_ids = set(target['id'])
    dfs = [optimal_df, greedy_df, heuristic_df]
    prefixes = ['ilp', 'greedy', 'heuristic']
    for df in dfs:
        df['aspects'] = df['aspects'].apply(lambda x: str(x).split(','))
        reported_ids = reported_ids.intersection(set(df['id']))
    reported_ids = list(reported_ids)

    report = pd.DataFrame(columns=[
        'greedy coverage',
        'greedy overall cost',
        'greedy solve time',
        'heuristic coverage',
        'heuristic overall cost',
        'heuristic solve time',
        'n_optimal',
        'n_solution',
        'ratio',
    ])
    full = pd.DataFrame(data={'id': reported_ids})
    target = target.set_index(['id'])
    full['aspects'] = full['id'].map(target['aspects'])
    full['sentences'] = full['id'].map(target['sentences'].apply(lambda x: ' . '.join(x)))
    for prefix, df in tqdm(zip(prefixes, dfs), desc='Evaluating', total=len(dfs)):
        df = df.set_index(['id'])
        full['{} aspects'.format(prefix)] = full['id'].map(df['aspects'])
        full['{} coverage'.format(prefix)] = full.apply(lambda row:
                                                        coverage_ratio(row['{} aspects'.format(prefix)],
                                                                       row['aspects']),
                                                        axis=1)

        full['{} objective value'.format(prefix)] = full['id'].map(df['objective value'])
        full['{} solve time'.format(prefix)] = full['id'].map(df['solve time'])

    full['greedy coverage ratio'] = full.apply(
        lambda row: row['greedy coverage'] / row['ilp coverage'], axis=1)
    full['greedy overall cost ratio'] = full.apply(
        lambda row: row['greedy objective value'] / row['ilp objective value'], axis=1)
    full['greedy solve time ratio'] = full.apply(
        lambda row: row['greedy solve time'] / row['ilp solve time'], axis=1)

    full['heuristic coverage ratio'] = full.apply(
        lambda row: row['heuristic coverage'] / row['ilp coverage'], axis=1)
    full['heuristic overall cost ratio'] = full.apply(
        lambda row: row['heuristic objective value'] / row['ilp objective value'], axis=1)
    full['heuristic solve time ratio'] = full.apply(
        lambda row: row['heuristic solve time'] / row['ilp solve time'], axis=1)

    report.loc[0] = [
        full[full['ilp solve time'] < 100]['greedy coverage ratio'].mean(),
        full[full['ilp solve time'] < 100]['greedy overall cost ratio'].mean(),
        full[full['ilp solve time'] < 100]['greedy solve time ratio'].mean(),
        full[full['ilp solve time'] < 100]['heuristic coverage ratio'].mean(),
        full[full['ilp solve time'] < 100]['heuristic overall cost ratio'].mean(),
        full[full['ilp solve time'] < 100]['heuristic solve time ratio'].mean(),
        n_optimal,
        n_solution,
        n_optimal / n_solution
    ]
    report.to_csv(args.out, index=False)


if __name__ == '__main__':
    export_comparisons(parse_arguments())

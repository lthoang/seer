import os
import argparse

import pandas as pd
import numpy as np
from tqdm import tqdm
from statistics import harmonic_mean
from pandas.errors import EmptyDataError

from ..explanation_construction.explanation_generation import get_target_explanations
from ..explanation_construction.evaluate import coverage_ratio, bleu_score, rouge_score


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indirs', type=str,
                        default='result/path1,result/path2')
    parser.add_argument('-t', '--target', type=str, default='dist/test.csv',
                        help='target file path')
    parser.add_argument('-c', '--candidates', type=str, help='Candidates ids')
    parser.add_argument('-p', '--prefixes', type=str, default='model1,model2')
    parser.add_argument('-o', '--out', default='result')
    args = parser.parse_args()
    print('')
    return args


def export_comparisons(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    target = get_target_explanations(args.target, args.candidates)

    paths = args.indirs.split(',')
    input_prefixes = args.prefixes.split(',')
    dfs, prefixes = [], []
    for prefix, result_path in tqdm(zip(input_prefixes, paths), desc='Initializing', total=len(paths)):
        if os.path.exists(result_path):
            try:
                df = pd.read_csv(result_path)
                df = df[df['sentences'].notnull()]
                print(prefix, len(df))
                df['aspects'] = df['aspects'].apply(lambda x: str(x).split(','))
                if 'n_selected_sentences' not in df.columns:
                    df['n_selected_sentences'] = 0
                if 'n_selected_reviews' not in df.columns:
                    df['n_selected_reviews'] = 0
                dfs.append(df)
                prefixes.append(prefix)
            except EmptyDataError:
                print('WARN - File empty {}'.format(result_path))
        else:
            print('WARN - File not found {}'.format(result_path))

    reported_ids = set(target['id'])
    for df in dfs:
        reported_ids = reported_ids.intersection(set(df['id']))
    reported_ids = list(reported_ids)
    print('# reported comparisons:', len(reported_ids))

    report = pd.DataFrame(columns=[
        'model',
        'coverage',
        'bleu',
        'bleu_1',
        'bleu_2',
        'bleu_3',
        'bleu_4',
        'rouge_1/f_score',
        'rouge_1/r_score',
        'rouge_1/p_score',
        'rouge_2/f_score',
        'rouge_2/r_score',
        'rouge_2/p_score',
        'rouge_l/f_score',
        'rouge_l/r_score',
        'rouge_l/p_score',
        'average',
        'harmean',
        'n_selected_sentences',
        'n_selected_reviews',
    ])
    full = pd.DataFrame(data={'id': reported_ids})
    target = target.set_index(['id'])
    full['aspects'] = full['id'].map(target['aspects'])
    full['sentences'] = full['id'].map(target['sentences'].apply(lambda x: ' . '.join(x)))
    for idx, (prefix, df) in tqdm(enumerate(zip(prefixes, dfs)), desc='Evaluating', total=len(dfs)):
        df = df.set_index(['id'])
        full['{} aspects'.format(prefix)] = full['id'].map(df['aspects'])
        full['{} sentences'.format(prefix)] = full['id'].map(df['sentences'])
        full['{} coverage'.format(prefix)] = full.apply(lambda row:
                                                        coverage_ratio(row['{} aspects'.format(prefix)],
                                                                       row['aspects']),
                                                        axis=1)
        full['{} bleu_full'.format(prefix)] = full.apply(lambda row:
                                                         bleu_score(row['{} sentences'.format(prefix)],
                                                                    row['sentences']),
                                                         axis=1)
        full['{} bleu'.format(prefix)] = full['{} bleu_full'.format(prefix)].apply(lambda x: x[0])
        full['{} bleu_1'.format(prefix)] = full['{} bleu_full'.format(prefix)].apply(lambda x: x[1][0])
        full['{} bleu_2'.format(prefix)] = full['{} bleu_full'.format(prefix)].apply(lambda x: x[1][1])
        full['{} bleu_3'.format(prefix)] = full['{} bleu_full'.format(prefix)].apply(lambda x: x[1][2])
        full['{} bleu_4'.format(prefix)] = full['{} bleu_full'.format(prefix)].apply(lambda x: x[1][3])

        full['{} rouge'.format(prefix)] = full.apply(lambda row:
                                                    rouge_score(row['{} sentences'.format(prefix)],
                                                                row['sentences']),
                                                    axis=1)
        full['{} rouge_1/f_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_1/f_score'])
        full['{} rouge_1/r_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_1/r_score'])
        full['{} rouge_1/p_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_1/p_score'])
        full['{} rouge_2/f_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_2/f_score'])
        full['{} rouge_2/r_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_2/r_score'])
        full['{} rouge_2/p_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_2/p_score'])
        full['{} rouge_l/f_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_l/f_score'])
        full['{} rouge_l/r_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_l/r_score'])
        full['{} rouge_l/p_score'.format(prefix)] = full['{} rouge'.format(prefix)].apply(lambda x: x['rouge_l/p_score'])

        full['{} n_selected_sentences'.format(prefix)] = full['id'].map(df['n_selected_sentences'])
        full['{} n_selected_reviews'.format(prefix)] = full['id'].map(df['n_selected_reviews'])

        full = full.drop(['{} bleu_full'.format(prefix), '{} rouge'.format(prefix)], axis=1)

        full['{} average'.format(prefix)] = full.apply(
            lambda row: np.mean([
                float(row['{} bleu_1'.format(prefix)]),
                float(row['{} bleu_3'.format(prefix)]),
                float(row['{} rouge_1/r_score'.format(prefix)]),
                float(row['{} rouge_l/r_score'.format(prefix)])]), axis=1)
        full['{} harmean'.format(prefix)] = full.apply(
            lambda row: harmonic_mean([
                float(row['{} bleu_1'.format(prefix)]),
                float(row['{} bleu_3'.format(prefix)]),
                float(row['{} rouge_1/r_score'.format(prefix)]),
                float(row['{} rouge_l/r_score'.format(prefix)])]), axis=1)

        report.loc[idx] = [
            prefix,
            full['{} coverage'.format(prefix)].mean(),
            full['{} bleu'.format(prefix)].mean(),
            full['{} bleu_1'.format(prefix)].mean(),
            full['{} bleu_2'.format(prefix)].mean(),
            full['{} bleu_3'.format(prefix)].mean(),
            full['{} bleu_4'.format(prefix)].mean(),
            full['{} rouge_1/f_score'.format(prefix)].mean(),
            full['{} rouge_1/r_score'.format(prefix)].mean(),
            full['{} rouge_1/p_score'.format(prefix)].mean(),
            full['{} rouge_2/f_score'.format(prefix)].mean(),
            full['{} rouge_2/r_score'.format(prefix)].mean(),
            full['{} rouge_2/p_score'.format(prefix)].mean(),
            full['{} rouge_l/f_score'.format(prefix)].mean(),
            full['{} rouge_l/r_score'.format(prefix)].mean(),
            full['{} rouge_l/p_score'.format(prefix)].mean(),
            full['{} average'.format(prefix)].mean(),
            full['{} harmean'.format(prefix)].mean(),
            full['{} n_selected_sentences'.format(prefix)].mean(),
            full['{} n_selected_reviews'.format(prefix)].mean(),
        ]

    full.to_csv(os.path.join(args.out, 'seer_comparisons_full.csv'), index=False)
    report.to_csv(os.path.join(args.out, 'baselines.csv'), index=False)


if __name__ == '__main__':
    export_comparisons(parse_arguments())

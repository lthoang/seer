import os
import argparse
import pandas as pd
from ..utils import lcs
from ..metrics.bleu import compute_bleu
from ..metrics.rouge import rouge


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, default='dist/explanations.csv',
                        help='Explanation file path')
    parser.add_argument('-gt', '--ground_truth', type=str, default='dist/test.csv',
                        help='Ground truth file path')
    parser.add_argument('-o', '--out', type=str, default='result/evaluation.csv',
                        help='Output file path')
    return parser.parse_args()


def add_id_column(df):
    df['id'] = df['reviewerID'].map(str) + '-' + df['asin'].map(str)
    return df


def coverage_ratio(lst, gt_lst):
    return len(lcs(sorted(gt_lst), sorted(lst))) / len(gt_lst) if len(gt_lst) > 0 else 0.


def bleu_score(sentences, gt_sentences):
    return compute_bleu([[gt_sentences.split()]], [sentences.split()])


def rouge_score(sentences, gt_sentences):
    return rouge([sentences], [gt_sentences])


def evaluate(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    print('read data')
    gt = pd.read_csv(args.ground_truth)
    gt = add_id_column(gt)
    df = pd.read_csv(args.input)
    df = add_id_column(df)

    df = df[df['id'].isin(gt['id'])]

    gt = gt.set_index(['id'])

    df['gt sentences'] = df['id'].map(gt['sentences'])

    df['gt aspects'] = df['id'].map(gt['aspects'])

    print('compute coverage')
    df['coverage'] = df.apply(
        lambda row: coverage_ratio(row['aspects'], row['gt aspects']), axis=1)

    print('compute bleu')
    df['bleu_full'] = df.apply(
        lambda row: bleu_score(row['sentences'], row['gt sentences']), axis=1)

    df['bleu'] = df['bleu_full'].apply(lambda x: x[0])
    df['bleu_1'] = df['bleu_full'].apply(lambda x: x[1][0])
    df['bleu_2'] = df['bleu_full'].apply(lambda x: x[1][1])
    df['bleu_3'] = df['bleu_full'].apply(lambda x: x[1][2])
    df['bleu_4'] = df['bleu_full'].apply(lambda x: x[1][3])

    print('compute rouge')
    df['rouge'] = df.apply(
        lambda row: rouge_score(row['sentences'], row['gt sentences']), axis=1)

    df['rouge_1/f_score'] = df['rouge'].apply(lambda x: x['rouge_1/f_score'])
    df['rouge_1/r_score'] = df['rouge'].apply(lambda x: x['rouge_1/r_score'])
    df['rouge_1/p_score'] = df['rouge'].apply(lambda x: x['rouge_1/p_score'])
    df['rouge_2/f_score'] = df['rouge'].apply(lambda x: x['rouge_2/f_score'])
    df['rouge_2/r_score'] = df['rouge'].apply(lambda x: x['rouge_2/r_score'])
    df['rouge_2/p_score'] = df['rouge'].apply(lambda x: x['rouge_2/p_score'])
    df['rouge_l/f_score'] = df['rouge'].apply(lambda x: x['rouge_l/f_score'])
    df['rouge_l/r_score'] = df['rouge'].apply(lambda x: x['rouge_l/r_score'])
    df['rouge_l/p_score'] = df['rouge'].apply(lambda x: x['rouge_l/p_score'])

    print('export to file')
    df[[
        'id',
        'reviewerID',
        'asin',
        'sentences',
        'gt sentences',
        'aspects',
        'gt aspects',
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
        'rouge_l/p_score'
    ]].to_csv(args.out, index=False)


if __name__ == '__main__':
    evaluate(parse_arguments())

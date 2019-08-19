from util import *
from ..common.defs import *
from metrics import *
from efm import EFMEvaluator
from mter import MTERReader
from random_seed import set_random_seed
from uflp_ext import Company, Customer, Facility, FacilityTypeDemand, solve_uflp_ext
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from itertools import chain
from tqdm import tqdm
import os
import csv
import sys
import argparse
import traceback
import pandas as pd
import numpy as np

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indirs', type=str, default='random_result_path,default_result_path')
  parser.add_argument('-gt', '--ground_truth', type=str, default='data/test.csv')
  parser.add_argument('-p', '--prefixes', type=str, default='random,default')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  directories = args.indirs.split(',')
  prefixes = args.prefixes.split(',')

  test = pd.read_csv(args.ground_truth)
  test['id'] = test['reviewerID'].map(str) + '-' + test['asin'].map(str)
  full = test.groupby(['id'])['sentence'].apply(lambda x: ' . '.join(x)).reset_index(name='gt sentences')
  full['user'] = full['id'].map(test.groupby(['id'])['reviewerID'].unique().apply(lambda x: x[0]))
  full['item'] = full['id'].map(test.groupby(['id'])['asin'].unique().apply(lambda x: x[0]))
  full['gt_aspects'] = full['id'].map(test.groupby(['id'])['aspect'].apply(list))
  dfs = []
  ids = []
  for directory, prefix in zip(directories, prefixes):
    result_path = os.path.join(directory, SENTENCE_SELECTION_OUTPUT_FILENAME)
    if os.path.exists(result_path):
      generated = pd.read_csv(result_path)
      generated['id'] = generated['user'].map(str) + '-' + generated['item'].map(str)
      generated['sentence_count'] = generated['selected sentences'].apply(lambda x: len(x.split('.')))
      generated['gt_sentence_count'] = generated['gt sentences'].apply(lambda x: len(x.split('.')))
      dfs.append(generated)
      ids.append(prefix)
    else:
      print('WARN - File not found {}'.format(result_path))

  coherenceReviewIds = set(full['id'])
  reviewIds = set(full['id'])
  for df in dfs:
    reviewIds = reviewIds.intersection(set(df['id']))
    coherenceReviewIds = coherenceReviewIds.intersection(set(df[df['sentence_count'] > 1]['id']))
    coherenceReviewIds = coherenceReviewIds.intersection(set(df[df['gt_sentence_count'] > 1]['id']))

  headers = [
    'id',
    'n_ids',
    'n_valid_ids',
    'n_review',
    'n_sentences',
    'gt coherence',
    'coherence',
    'coverage',
    'bleu',
    'rouge_1/f_score',
    'rouge_2/f_score',
    'rouge_l/f_score',
  ]
  summary = pd.DataFrame(columns=headers)
  nIds = len(full)
  print('# avail ids:', nIds)
  full = full[full['id'].isin(list(coherenceReviewIds))]
  nValidIds = len(full)
  print('# valid coherence ids:', nValidIds)
  for idx, df in zip(ids, dfs):
    df = df.set_index(['id'])
    col_selected = '{}_selected sentences'.format(idx)
    col_aspects = '{}_aspects'.format(idx)
    col_coverage = '{}_coverage'.format(idx)
    col_n_review = '{}_n_reviews'.format(idx)
    col_n_sentences = '{}_n_sentences'.format(idx)
    col_gt_coherence = '{}_gt coherence'.format(idx)
    col_coherence = '{}_coherence'.format(idx)
    col_bleu = '{}_bleu'.format(idx)
    col_bleu_full = '{}_bleu_full'.format(idx)
    col_rouge1f = '{}_rouge_1/f_score'.format(idx)
    col_rouge2f = '{}_rouge_2/f_score'.format(idx)
    col_rougelf = '{}_rouge_l/f_score'.format(idx)

    full[col_selected] = full['id'].map(df['selected sentences'])
    full[col_aspects] = full['id'].map(df['aspects'])
    full[col_coverage] = full['id'].map(df['coverage'])
    full[col_n_review] = full['id'].map(df['n_selected_reviews'])
    full[col_n_sentences] = full['id'].map(df['n_selected_sentences'])
    full[col_gt_coherence] = full['id'].map(df['gt coherence cosine'])
    full[col_coherence] = full['id'].map(df['coherence cosine'])
    full[col_bleu] = full['id'].map(df['bleu'])
    full[col_bleu_full] = full['id'].map(df['bleu_full'])
    full[col_rouge1f] = full['id'].map(df['rouge_1/f_score'])
    full[col_rouge2f] = full['id'].map(df['rouge_2/f_score'])
    full[col_rougelf] = full['id'].map(df['rouge_l/f_score'])
    s = [
      idx,
      nIds,
      nValidIds,
      np.mean(full[col_n_review]),
      np.mean(full[col_n_sentences]),
      np.mean(full[col_gt_coherence]),
      np.mean(full[col_coherence]),
      np.mean(full[col_coverage]),
      np.mean(full[col_bleu]),
      np.mean(full[col_rouge1f]),
      np.mean(full[col_rouge2f]),
      np.mean(full[col_rougelf]),
    ]
    summary = summary.append(pd.DataFrame([s], columns=headers))

  full.to_csv(os.path.join(args.out, SENTENCE_SELECTION_EVAL_FILENAME), index=False)
  summary.to_csv(os.path.join(args.out, SENTENCE_SELECTION_SUMMARY_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_arguments())
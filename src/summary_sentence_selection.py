from util import *
from defs import *
from metrics import *
from efm import EFMEvaluator
from mter import MTEREvaluator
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
  test['reviewID'] = test['reviewerID'].map(str) + '-' + test['asin'].map(str)
  full = test.groupby(['reviewID'])['sentence'].apply(lambda x: ' . '.join(x)).reset_index(name='gt sentences')
  full['user'] = full['reviewID'].map(test.groupby(['reviewID'])['reviewerID'].unique().apply(lambda x: x[0]))
  full['item'] = full['reviewID'].map(test.groupby(['reviewID'])['asin'].unique().apply(lambda x: x[0]))
  full['gt_aspects'] = full['reviewID'].map(test.groupby(['reviewID'])['aspect'].apply(list))
  dfs = []
  ids = []
  for directory, prefix in zip(directories, prefixes):
    result_path = os.path.join(directory, SENTENCE_SELECTION_OUTPUT_FILENAME)
    if os.path.exists(result_path):
      generated = pd.read_csv(result_path)
      generated['reviewID'] = generated['user'].map(str) + '-' + generated['item'].map(str)
      generated['sentence_count'] = generated['selected'].apply(lambda x: len(x.split('.')))
      generated['gt_sentence_count'] = generated['gt sentences'].apply(lambda x: len(x.split('.')))
      dfs.append(generated)
      ids.append(prefix)
    else:
      print('WARN - File not found {}'.format(result_path))

  coherenceReviewIds = set(full['reviewID'])
  reviewIds = set(full['reviewID'])
  for df in dfs:
    reviewIds = reviewIds.intersection(set(df['reviewID']))
    coherenceReviewIds = coherenceReviewIds.intersection(set(df[df['sentence_count'] > 1]['reviewID']))
    coherenceReviewIds = coherenceReviewIds.intersection(set(df[df['gt_sentence_count'] > 1]['reviewID']))

  headers = [
    'id',
    'n_review',
    'n_sentences',
    'gt coherence',
    'coherence',
    'aspect coverage',
    'bleu',
    'geo_mean',
    'rouge_1/f_score',
    # 'rouge_1/r_score',
    # 'rouge_1/p_score',
    'rouge_2/f_score',
    # 'rouge_2/r_score',
    # 'rouge_2/p_score',
    'rouge_l/f_score',
    # 'rouge_l/r_score',
    # 'rouge_l/p_score'
  ]
  summary = pd.DataFrame(columns=headers)

  print('# original ids:', len(full))
  full = full[full['reviewID'].isin(list(reviewIds))]
  print('# avail ids:', len(full))
  for idx, df in zip(ids, dfs):
    df = df.set_index(['reviewID'])
    col_selected = '{}_selected'.format(idx)
    col_aspects = '{}_aspects'.format(idx)
    col_aspect_coverage = '{}_aspect coverage'.format(idx)
    col_n_review = '{}_n_reviews'.format(idx)
    col_n_sentences = '{}_n_sentences'.format(idx)
    col_gt_coherence = '{}_gt_coherence'.format(idx)
    col_coherence = '{}_coherence'.format(idx)
    col_bleu = '{}_bleu'.format(idx)
    col_geo_mean = '{}_geo_mean'.format(idx)
    col_ngramprecisions = '{}_n-gram precisions'.format(idx)
    col_bleu_full = '{}_bleu_full'.format(idx)
    col_rouge1f = '{}_rouge_1/f_score'.format(idx)
    # col_rouge1r = '{}_rouge_1/r_score'.format(idx)
    # col_rouge1p = '{}_rouge_1/p_score'.format(idx)
    col_rouge2f = '{}_rouge_2/f_score'.format(idx)
    # col_rouge2r = '{}_rouge_2/r_score'.format(idx)
    # col_rouge2p = '{}_rouge_2/p_score'.format(idx)
    col_rougelf = '{}_rouge_l/f_score'.format(idx)
    # col_rougelr = '{}_rouge_l/r_score'.format(idx)
    # col_rougelp = '{}_rouge_l/p_score'.format(idx)

    full[col_selected] = full['reviewID'].map(df['selected'])
    full[col_aspects] = full['reviewID'].map(df['aspects'])
    full[col_aspect_coverage] = full['reviewID'].map(df['aspect coverage'])
    full[col_n_review] = full['reviewID'].map(df['selected companies']).apply(lambda x: len(str(x).split(',')))
    full[col_n_sentences] = full['reviewID'].map(df['selected facilities']).apply(lambda x: len(str(x).split(',')))
    full[col_gt_coherence] = full['reviewID'].map(df['gt coherence cosine'])
    full[col_coherence] = full['reviewID'].map(df['coherence cosine'])
    full[col_bleu] = full['reviewID'].map(df['bleu'])
    full[col_geo_mean] = full['reviewID'].map(df['geo_mean'])
    full[col_ngramprecisions] = full['reviewID'].map(df['n-gram precisions'])
    full[col_bleu_full] = full['reviewID'].map(df['bleu_full'])
    full[col_rouge1f] = full['reviewID'].map(df['rouge_1/f_score'])
    # full[col_rouge1r] = full['reviewID'].map(df['rouge_1/r_score'])
    # full[col_rouge1p] = full['reviewID'].map(df['rouge_1/p_score'])
    full[col_rouge2f] = full['reviewID'].map(df['rouge_2/f_score'])
    # full[col_rouge2r] = full['reviewID'].map(df['rouge_2/r_score'])
    # full[col_rouge2p] = full['reviewID'].map(df['rouge_2/p_score'])
    full[col_rougelf] = full['reviewID'].map(df['rouge_l/f_score'])
    # full[col_rougelr] = full['reviewID'].map(df['rouge_l/r_score'])
    # full[col_rougelp] = full['reviewID'].map(df['rouge_l/p_score'])
    s = [
      idx,
      np.mean(full[col_n_review]),
      np.mean(full[col_n_sentences]),
      np.mean(full[full['reviewID'].isin(list(coherenceReviewIds))][col_gt_coherence]),
      np.mean(full[full['reviewID'].isin(list(coherenceReviewIds))][col_coherence]),
      np.mean(full[col_aspect_coverage]),
      np.mean(full[col_bleu]),
      np.mean(full[col_geo_mean]),
      np.mean(full[col_rouge1f]),
      # np.mean(full[col_rouge1r]),
      # np.mean(full[col_rouge1p]),
      np.mean(full[col_rouge2f]),
      # np.mean(full[col_rouge2r]),
      # np.mean(full[col_rouge2p]),
      np.mean(full[col_rougelf]),
      # np.mean(full[col_rougelr]),
      # np.mean(full[col_rougelp])
    ]
    summary = summary.append(pd.DataFrame([s], columns=headers))

  full.to_csv(os.path.join(args.out, SENTENCE_SELECTION_EVAL_FILENAME), index=False)
  summary.to_csv(os.path.join(args.out, SENTENCE_SELECTION_SUMMARY_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_arguments())
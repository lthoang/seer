from defs import *
from collections import OrderedDict
from tqdm import tqdm
import os
import sys
import argparse
import pandas as pd
import numpy as np

VALID_IDS_FILENAME = 'valid_ids.csv'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indirs', type=str, default='explanation_result1,explanation_result2')
  parser.add_argument('-p', '--prefixes', type=str, default='r1,r2')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  directories = args.indirs.split(',')
  prefixes = args.prefixes.split(',')

  dfs = []
  ids = []
  reviewIds = None
  for directory, prefix in zip(directories, prefixes):
    explanationPath = os.path.join(directory, EXPLANATION_OUTPUT_FILENAME)
    print('Get data in {}'.format(explanationPath))
    if os.path.exists(explanationPath):
      generated = pd.read_csv(explanationPath)
      if generated.empty or len(generated) == 0:
        print('WARN - Empty dataframe {}'.format(explanationPath))
        continue
      generated['id'] = generated['user'].map(str) + '-' + generated['item'].map(str)
      if reviewIds is None:
        reviewIds = set(generated['id'])
      dfs.append(generated)
      ids.append(prefix)
      reviewIds = reviewIds.intersection(set(generated[generated['n_selected_sentences'] > 1]['id']))
      reviewIds = reviewIds.intersection(set(generated[generated['n_gt_sentences'] > 1]['id']))
    else:
      print('WARN - File not found {}'.format(explanationPath))

  nValidIds = len(reviewIds)
  print('# valid coherence ids:', nValidIds)
  reviewIds = list(reviewIds)

  pd.DataFrame(data={'reviewID': reviewIds}).to_csv(os.path.join(args.out, VALID_IDS_FILENAME), index=False)

  data = OrderedDict({
    'id': [],
    'n_valid_ids': [],
    'n_review': [],
    'n_sentence': [],
    'gt coherence': [],
    'coherence': [],
    'coverage': [],
    'bleu': [],
    'rouge_l/f_score': [],
  })
  for idx, generated in zip(ids, dfs):
    generated = generated[generated['id'].isin(reviewIds)]
    print('Summarizing {}'.format(idx))
    data['id'].append(idx)
    data['n_valid_ids'].append(nValidIds)
    data['n_review'].append(np.mean(generated['n_selected_reviews']))
    data['n_sentence'].append(np.mean(generated['n_selected_sentences']))
    data['gt coherence'].append(np.mean(generated['gt coherence cosine']))
    data['coherence'].append(np.mean(generated['coherence cosine']))
    data['coverage'].append(np.mean(generated['coverage']))
    data['bleu'].append(np.mean(generated['bleu']))
    data['rouge_l/f_score'].append(np.mean(generated['rouge_l/f_score']))

  summary = pd.DataFrame(data=data)
  summary.to_csv(os.path.join(args.out, EXPLANATION_SUMMARY_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_arguments())

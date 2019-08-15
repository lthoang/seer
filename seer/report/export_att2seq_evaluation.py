from util import *
from ..common.defs import *
from bleu import compute_bleu
from rouge import rouge
from metrics import pairs_coherence
from tqdm import tqdm
from generate_explanation import EXPLANATION_OUTPUT_HEADER
import os
import sys
import csv
import argparse
import numpy as np
import pandas as pd
import traceback

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', type=str, default='data/att2seq.txt', help='Input path')
  parser.add_argument('-t', '--target', type=str, default='data/test.csv', help='Ground truth')
  parser.add_argument('-ui', '--user_column', type=int, default=0)
  parser.add_argument('-ii', '--item_column', type=int, default=1)
  parser.add_argument('-ei', '--explanation_column', type=int, default=3)
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  df = pd.read_csv(args.input, header=None, sep='\t')
  df = df.rename({args.user_column:'user', args.item_column: 'item', args.explanation_column: 'explanation'}, axis=1)
  df = df[['user', 'item', 'explanation']]
  df['reviewID'] = df['user'].map(str) + '-' + df['item'].map(str)
  test = pd.read_csv(args.target)
  test['reviewID'] = test['reviewerID'].map(str) + '-' + test['asin'].map(str)
  test['instance'] = test['reviewID'].map(str) + '-' + test['sentence'].map(str)
  test.drop_duplicates('instance', inplace=True)
  df['gt sentences'] = df['reviewID'].map(test.groupby(['reviewID'])['sentence'].apply(lambda x: ' . '.join(x)))
  df['gt aspects'] = df['reviewID'].map(test.groupby(['reviewID'])['aspect'].apply(list))
  df['unique aspects'] = df['gt aspects'].apply(lambda x: list(set(x)))
  df['aspects'] = df.apply(lambda row: sum([[aspect for _ in range(str(row['explanation']).split().count(aspect))] for aspect in row['unique aspects']], []), axis=1)
  df['coverage'] = df.apply(lambda row: len(lcs(sorted(row['gt aspects']), sorted(row['aspects']))) / len(row['gt aspects']) if len(row['gt aspects']) > 0 else 0.0, axis=1)
  with open(os.path.join(args.out, EXPLANATION_OUTPUT_FILENAME), 'w') as f:
    writer = csv.DictWriter(f, fieldnames=EXPLANATION_OUTPUT_HEADER)
    writer.writeheader()
    for _, row in tqdm(df.iterrows()):
      try:
        explanation = ' . '.join([sentence for sentence in row['explanation'].split('.') if len(sentence) > 0])
        record = {'user': row['user'], 'item': row['item'], 'reviewID': row['reviewID'], 'gt sentences': row['gt sentences'], 'explanation': explanation}

        gtCoherenceJaccard = pairs_coherence(row['gt sentences'].split('.'), sim_type='jaccard')
        explanationCoherenceJaccard = pairs_coherence(explanation.split('.'), sim_type='jaccard')
        gtCoherenceCosine = pairs_coherence(row['gt sentences'].split('.'), sim_type='cosine')
        explanationCoherenceCosine = pairs_coherence(explanation.split('.'), sim_type='cosine')
        bleuScore = compute_bleu([[row['gt sentences'].split()]], [explanation.split()], max_order=MAX_ORDER_BLEU)
        record['gt aspects'] = array2string(row['gt aspects'])
        record['aspects'] = array2string(row['aspects'])
        coverage = len(lcs(sorted(row['gt aspects']), sorted(row['aspects']))) / len(row['gt aspects']) if len(row['gt aspects']) > 0 else 0.0
        record['coverage'] = coverage
        record['gt coherence jaccard'] = gtCoherenceJaccard
        record['coherence jaccard'] = explanationCoherenceJaccard
        record['gt coherence cosine'] = gtCoherenceCosine
        record['coherence cosine'] = explanationCoherenceCosine
        record['bleu'] = bleuScore[0]
        record['bleu_full'] = bleuScore
        record['n_gt_sentences'] = len(row['gt sentences'].split('.'))
        record['n_selected_sentences'] = len(explanation.split('.'))
        record.update(rouge([explanation], [row['gt sentences']]))
        writer.writerow(record)
      except Exception:
        exc_type, exc_value, exc_traceback = sys.exc_info()
        print("*** print_tb:")
        traceback.print_tb(exc_traceback, limit=1, file=sys.stdout)
        print( "*** print_exception:")
        traceback.print_exception(exc_type, exc_value, exc_traceback, limit=2, file=sys.stdout)
  print('Done')

if __name__ == '__main__':
  main(parse_arguments())


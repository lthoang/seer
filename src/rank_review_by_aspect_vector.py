import os
import math
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from efm_output_parser import EfmOutputParser
from defs import *
from util import *
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu
N = 5

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  return parser.parse_args()

def to_aspect_vec(aspect_count, efm_parser):
  aspect_dict = efm_parser.feature_dict
  aspect_vec = np.zeros(len(aspect_dict))
  aspect_count = {str(x.split(':')[0]): int(x.split(':')[1]) for x in aspect_count.split(' ')}
  for aspect, count in aspect_count.items():
    if aspect in aspect_dict:
      aspect_vec[aspect_dict[aspect]] = to_aspect_score(count)
  return aspect_vec

def to_aspect_score(count):
  return (1. + (N - 1) * ((2 / (1 + math.exp(-count)) - 1))) if count > 0 else 0.

def compute_cosine_similarity(x_list, y_list):
  sim = []
  for x, y in tqdm(zip(x_list, y_list), desc='compute cosine similarity'):
    sim += [cosine_similarity(x.reshape(1, len(x)), y.reshape(1, len(y))).sum()]
  return pd.Series(sim).values

def compute_bleu(references, hypotheses):
  '''
  Compute BLEU score for all reviews pairs.
  '''
  bleu_scores = []
  for reference, hypothesis in tqdm(zip(references, hypotheses), desc='Compute bleu scores'):
    bleu_scores += [sentence_bleu([reference], hypothesis)]
  return pd.Series(bleu_scores).values

def main(args):
  efm_parser = EfmOutputParser(args.indir, args.efm_dir)
  test_df = pd.read_csv(os.path.join(args.indir, REVIEW_TEST_FILE))
  # test_df['user_id'] = test_df['reviewerID'].map(efm_parser.user2index)
  user_aspect = efm_parser.get_predicted_user_aspect_vec()
  test_df['predict_aspect_vec'] = test_df['reviewerID'].map(str).map(user_aspect)
  test_df['gt_aspect_vec'] = test_df['aspect_count'].apply(lambda x: to_aspect_vec(x, efm_parser))
  train_df = pd.read_csv(os.path.join(args.indir, REVIEW_TRAIN_FILE))
  train_df = train_df.add_suffix('_train')
  train_df['aspect_vec'] = train_df['aspect_count_train'].apply(lambda x: to_aspect_vec(x, efm_parser))
  merged_df = test_df.merge(train_df, left_on='asin', right_on='asin_train')
  merged_df['cosine_sim_gt'] = compute_cosine_similarity(list(merged_df['gt_aspect_vec']), list(merged_df['aspect_vec']))
  merged_df['cosine_sim_predict'] = compute_cosine_similarity(list(merged_df['predict_aspect_vec']), list(merged_df['aspect_vec']))
  merged_df['id'] = merged_df['asin'].map(str) + '-' + merged_df['reviewerID'].map(str) + '-' + merged_df['unixReviewTime'].map(str)
  merged_df = merged_df.sort_values(by=['id', 'cosine_sim_gt'], ascending=False).reset_index(drop=True).reset_index()
  merged_df['minIdx'] = merged_df['id'].map(merged_df.groupby(['id'])['index'].min())
  merged_df['rank_gt'] = merged_df['index'].map(int) - merged_df['minIdx'].map(int) + 1
  merged_df = merged_df.drop(columns=['index', 'minIdx'])
  merged_df = merged_df.sort_values(by=['id', 'cosine_sim_predict'], ascending=False).reset_index(drop=True).reset_index()
  merged_df['minIdx'] = merged_df['id'].map(merged_df.groupby(['id'])['index'].min())
  merged_df['rank_predict'] = merged_df['index'].map(int) - merged_df['minIdx'].map(int) + 1
  merged_df = merged_df.drop(columns=['index', 'minIdx'])
  merged_df['bleu'] = compute_bleu(list(merged_df['reviewText_train']), list(merged_df['reviewText']))
  merged_df[['id', 'asin', 'reviewerID', 'reviewerID_train', 'overall', 'overall_train', 'aspect_count', 'aspect_count_train', 'cosine_sim_gt', 'rank_gt', 'cosine_sim_predict', 'rank_predict', 'bleu', 'reviewText', 'reviewText_train', 'summary', 'summary_train']].to_csv(os.path.join(args.out, REVIEW_DIR, 'review.sim.csv'), index=False)

if __name__ == '__main__':
  main(parse_args())
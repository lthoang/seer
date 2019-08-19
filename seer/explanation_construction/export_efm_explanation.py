import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from ..utils import *
from ..common.defs import *
from efm import EFMEvaluator, get_matrices
from mter import MTERReader

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-r', '--rating_scale', type=int, default=5, help='Five star rating scale will have N = 5')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-a', '--alpha', type=float, default=0.5, help='Trace off weight factor between aspect ratings and overall ratings')
  parser.add_argument('-k', '--top_k', type=int, default=10, help='Top K recommendation')
  parser.add_argument('-n', '--n_top_feature', type=int, default=10, help='Top care features')
  parser.add_argument('-m', '--meta_strict_file', type=str, default='dist/metadata.strict')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  N = args.rating_scale
  user2index = load_dict(os.path.join(args.indir, USER_DICT_FILENAME))
  item2index = load_dict(os.path.join(args.indir, ITEM_DICT_FILENAME))
  aspect2index = load_dict(os.path.join(args.indir, ASPECT_DICT_FILENAME))
  index2user = {v:k for k, v in user2index.items()}
  index2item = {v:k for k, v in item2index.items()}
  index2aspect = {v:k for k, v in aspect2index.items()}
  train_file = os.path.join(args.indir, UIF_TRAIN_FILENAME)
  test_file = os.path.join(args.indir, UIF_TEST_FILENAME)
  [A, X, Y] = get_matrices(train_file, user2index, item2index, aspect2index, N)
  [A_t, _, _] = get_matrices(test_file, user2index, item2index, aspect2index, N)
  efm = EFMEvaluator(args.indir, args.efm_dir)
  test_df = pd.read_csv(test_file, header=None)
  users = set(test_df[0].tolist())
  X_ = efm.getEstimatedX()
  top_aspect_ids = X_.argsort()[:, -args.n_top_feature:]
  Y_ = efm.getEstimatedY()
  R_ = efm.getRankingScores(ranking_coefficient=args.alpha, n_top_features=10)
  results = []
  metadata = pd.read_json(args.meta_strict_file, lines=True)
  metadata = metadata.set_index(['asin'])
  for user_id in tqdm(users):
    recommendations = []
    cared_aspects = [index2aspect[aspect_id] for aspect_id in top_aspect_ids[user_id]]
    attention_scores = [X_[user_id, aspect_id] for aspect_id in top_aspect_ids[user_id]]
    record = {'user': index2user[user_id], 'cared aspects': cared_aspects, 'attention scores': attention_scores}
    rank = 0
    for i in (-R_[user_id]).argsort():
      if A[user_id, i] == 0:
        rank = rank + 1
        aspect_qualities = Y_[i, top_aspect_ids[user_id]]
        aspect_quality_rankings = [(index2aspect[top_aspect_ids[user_id, idx]], aspect_qualities[idx]) for idx in (-aspect_qualities).argsort()]
        explanation = {"best performance aspect": aspect_quality_rankings[0], "worst performance aspect": aspect_quality_rankings[-1]}
        recommendation = {'item': index2item[i], 'imUrl': metadata.loc[index2item[i], 'imUrl'], 'rank': rank, 'explanation': explanation, 'aspect quality rankings': aspect_quality_rankings}
        recommendations.append(recommendation)
      if rank == args.top_k:
        break
    record['recommendations'] = recommendations
    results.append(record)


  with open(os.path.join(args.out, 'recommendations.json'), 'w') as f:
    json.dump(results, f)

if __name__ == '__main__':
  main(parse_args())
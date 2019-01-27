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
from collections import OrderedDict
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
  parser.add_argument('-i', '--indirs', type=str, default='explanation_result1,explanation_result2')
  parser.add_argument('-gt', '--ground_truth', type=str, default='data/test.csv')
  parser.add_argument('-p', '--prefixes', type=str, default='r1,r2')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  directories = args.indirs.split(',')
  prefixes = args.prefixes.split(',')

  test = pd.read_csv(args.ground_truth)
  test['id'] = test['reviewerID'].map(str) + '-' + test['asin'].map(str)

  dfs = []
  ids = []
  reviewIds = set(test['id'])
  for directory, prefix in zip(directories, prefixes):
    explanationPath = os.path.join(directory, EXPLANATION_OUTPUT_FILENAME)
    if os.path.exists(explanationPath):
      generated = pd.read_csv(explanationPath)
      generated['id'] = generated['user'].map(str) + '-' + generated['item'].map(str)
      dfs.append(generated)
      ids.append(prefix)
      reviewIds = reviewIds.intersection(set(generated[generated['sentence_count'] > 1]['id']))
      reviewIds = reviewIds.intersection(set(generated[generated['gt_sentence_count'] > 1]['id']))
    else:
      print('WARN - File not found {}'.format(explanationPath))

  nIds = len(test['id'].unique())
  print('# avail ids:', nIds)
  nValidIds = len(reviewIds)
  print('# valid coherence ids:', nValidIds)
  data = OrderedDict({
    'id': ids,
    'n_ids': [nIds] * len(dfs),
    'n_valid_ids': [nValidIds] * len(dfs),
    'gt coherence': [np.mean(generated['gt coherence cosine']) for generated in dfs],
    'coherence': [np.mean(generated['coherence cosine']) for generated in dfs],
    'aspect coverage': [np.mean(generated['aspect coverage']) for generated in dfs],
    'bleu': [np.mean(generated['bleu']) for generated in dfs],
    'geo_mean': [np.mean(generated['geo_mean']) for generated in dfs],
    'rouge_l/f_score': [np.mean(generated['rouge_l/f_score']) for generated in dfs],
  })
  summary = pd.DataFrame(data=data)
  summary.to_csv(os.path.join(args.out, EXPLANATION_SUMMARY_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_arguments())

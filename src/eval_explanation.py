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
  parser.add_argument('-i', '--input', type=str, default='result_path')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput directory')
  return parser.parse_args()

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  generated = pd.read_csv(args.input)
  generated['reviewID'] = generated['user'].map(str) + '-' + generated['item'].map(str)
  reviewIds = set(generated['reviewID'])
  coherenceReviewIds = reviewIds.intersection(set(generated[generated['sentence_count'] > 1]['reviewID']))
  coherenceReviewIds = coherenceReviewIds.intersection(set(generated[generated['comprehensive_sentence_count'] > 1]['reviewID']))
  coherenceReviewIds = coherenceReviewIds.intersection(set(generated[generated['efm_sentence_count'] > 1]['reviewID']))
  coherenceReviewIds = coherenceReviewIds.intersection(set(generated[generated['mter_sentence_count'] > 1]['reviewID']))
  coherenceReviewIds = coherenceReviewIds.intersection(set(generated[generated['gt_sentence_count'] > 1]['reviewID']))
  nIds = len(generated)
  print('# avail ids:', nIds)
  generated = generated[generated['reviewID'].isin(list(coherenceReviewIds))]
  nValidIds = len(generated)
  print('# valid coherence ids:', nValidIds)
  data = OrderedDict({
    'n_ids': nIds,
    'n_valid_ids': nValidIds,
    'gt coherence': [np.mean(generated['gt coherence cosine'])],
    'template coherence': [np.mean(generated['template coherence cosine'])],
    'coherence': [np.mean(generated['coherence cosine'])],
    'comprehensive_coherence': [np.mean(generated['comprehensive_coherence cosine'])],
    'efm coherence': [np.mean(generated['efm_coherence cosine'])],
    'mter coherence': [np.mean(generated['mter_coherence cosine'])],
    'aspect coverage': [np.mean(generated['aspect coverage'])],
    'comprehensive aspect coverage': [np.mean(generated['comprehensive_aspect coverage'])],
    'efm aspect coverage': [np.mean(generated['efm_aspect coverage'])],
    'mter aspect coverage': [np.mean(generated['mter_aspect coverage'])],
    'bleu': [np.mean(generated['bleu'])],
    'comprehensive_bleu': [np.mean(generated['comprehensive_bleu'])],
    'efm_bleu': [np.mean(generated['efm_bleu'])],
    'mter_bleu': [np.mean(generated['mter_bleu'])],
    'geo_mean': [np.mean(generated['geo_mean'])],
    'comprehensive_geo_mean': [np.mean(generated['comprehensive_geo_mean'])],
    'efm_geo_mean': [np.mean(generated['efm_geo_mean'])],
    'mter_geo_mean': [np.mean(generated['mter_geo_mean'])],
    'rouge_l/f_score': [np.mean(generated['rouge_l/f_score'])],
    'comprehensive_rouge_l/f_score': [np.mean(generated['comprehensive_rouge_l/f_score'])],
    'efm_rouge_l/f_score': [np.mean(generated['efm_rouge_l/f_score'])],
    'mter_rouge_l/f_score': [np.mean(generated['mter_rouge_l/f_score'])]
  })
  summary = pd.DataFrame(data=data)
  summary.to_csv(os.path.join(args.out, EXPLANATION_SUMMARY_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_arguments())

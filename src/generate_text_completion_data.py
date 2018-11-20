import os
import sys
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from util import *
from defs import *
from efm import EfmOutputParser
from mter import MterOutputParser

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  parser.add_argument('-mter', '--mter_dir', type=str, default='data/mter_result')
  return parser.parse_args()

def export_text_completion_data(profile, efm_parser, mter_parser, path):
  df = profile
  df['item-aspect'] = df['asin'].map(str) + '-' + df['aspect'].map(str)
  df['aspect_score_efm'] = df['item-aspect'].map(get_efm_aspect_scores(efm_parser))
  df['uif'] = df[['reviewerID', 'asin', 'aspect']].apply(tuple, axis=1)
  df['aspect_score_mter'] = df['uif'].map(mter_parser.getAspectScore)
  df = df.drop(columns=['item-aspect', 'uif'])
  df.to_csv(path, index=False)
  print('Done export sentires data to', path)

def get_efm_aspect_scores(efm_parser):
  item2index = efm_parser.item2index
  aspect2index = efm_parser.aspect2index
  estimated_Y = efm_parser.getEstimatedY()
  aspect_scores = {}
  for item, item_id in item2index.items():
    for aspect, aspect_id in aspect2index.items():
      item_aspect = '{}-{}'.format(item, aspect)
      aspect_scores[item_aspect] = estimated_Y[item_id, aspect_id]
  return aspect_scores

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  input_dir = args.indir
  train = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
  validation = pd.read_csv(os.path.join(input_dir, SPLITTED_VALIDATION_FILE))
  validation = validation[validation['opinion'].isin(list(train['opinion']))] # keep only opinions appear in training data
  test = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))
  test = test[test['opinion'].isin(list(train['opinion']))] # keep only opinions appear in training data

  efm_parser = EfmOutputParser(args.indir, args.efm_dir)
  mter_parser = MterOutputParser(args.indir, args.mter_dir)
  mp.Process(target=export_text_completion_data, args=(train, efm_parser, mter_parser, os.path.join(args.out, TRAIN_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(validation, efm_parser, mter_parser, os.path.join(args.out, VALIDATION_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(test, efm_parser, mter_parser, os.path.join(args.out, TEST_FILENAME))).start()

if __name__ == '__main__':
  main(parse_args())
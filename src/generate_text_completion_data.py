import os
import sys
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from util import load_dict
from efm_output_parser import EfmOutputParser
from defs import SPLITTED_TRAIN_FILE, SPLITTED_TEST_FILE, SPLITTED_VALIDATION_FILE, TRAIN_FILENAME, TEST_FILENAME, VALIDATION_FILENAME, USER_DICT_FILENAME, ITEM_DICT_FILENAME

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result')
  return parser.parse_args()

def export_text_completion_data(profile, efm_parser, path):
  item2index = efm_parser.item2index
  aspect2index = efm_parser.aspect2index
  estimated_Y = efm_parser.getEstimatedY()

  item_aspect = {}
  for item, item_id in item2index.items():
    for aspect, aspect_id in aspect2index.items():
      item_aspect['{}-{}'.format(item, aspect)] = estimated_Y[item_id, aspect_id]
  df = profile
  df['item_id'] = df['asin'].map(item2index)
  df['item-aspect'] = df['item_id'].map(str) + '-' + df['aspect'].map(str)
  df['score'] = df['item-aspect'].map(item_aspect)
  df = df.drop(columns=['item-aspect', 'item_id'])
  df.to_csv(path, index=False)
  print('Done export sentires data to', path)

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
  mp.Process(target=export_text_completion_data, args=(train, efm_parser, os.path.join(args.out, TRAIN_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(validation, efm_parser, os.path.join(args.out, VALIDATION_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(test, efm_parser, os.path.join(args.out, TEST_FILENAME))).start()

if __name__ == '__main__':
  main(parse_args())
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
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_exported_result')
  return parser.parse_args()

def export_text_completion_data(profile, item2index, efm_parser, path):
  item_dict = efm_parser.item_dict
  aspect_dict = efm_parser.feature_dict
  estimated_Y = efm_parser.getEstimatedY()

  item_aspect = {}
  for item in item_dict.keys():
    for aspect in aspect_dict.keys():
      item_aspect['{}-{}'.format(item, aspect)] = estimated_Y[item_dict[item]][aspect_dict[aspect]]
  df = profile
  df['item_id'] = df['asin'].map(item2index)
  df['item-aspect'] = df['item_id'].map(str) + '-' + df['aspect'].map(str)
  df['score'] = df['item-aspect'].map(item_aspect)
  df = df.drop(columns=['item-aspect', 'item_id'])
  df = df[df['score'].notna()] # filter out unknown item-aspect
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

  item2index = load_dict(os.path.join(args.indir, ITEM_DICT_FILENAME))
  user2index = load_dict(os.path.join(args.indir, USER_DICT_FILENAME))

  efm_parser = EfmOutputParser(args.efm_dir)
  mp.Process(target=export_text_completion_data, args=(train, item2index, efm_parser, os.path.join(args.out, TRAIN_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(validation, item2index, efm_parser, os.path.join(args.out, VALIDATION_FILENAME))).start()
  mp.Process(target=export_text_completion_data, args=(test, item2index, efm_parser, os.path.join(args.out, TEST_FILENAME))).start()

if __name__ == '__main__':
  main(parse_args())
import os
import re
import argparse
import pandas as pd
from tqdm import tqdm
from util import save_dict, load_dict
from defs import SPLITTED_TRAIN_FILE, SPLITTED_TEST_FILE, USER_DICT_FILENAME, ITEM_DICT_FILENAME, HEADER_ARFF_EFM, EFM_ARFF_FILENAME, EFM_ARFF_TEST_FILENAME

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data/')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  return parser.parse_args()

def export_arff(profile, user2index, item2index, path):
  '''
  Transform profile data into input data of EFM algorithm of 'librec' library
  '''
  if len(profile) > 0:
    profile['total_sentiment'] = profile['sentiment'] * profile['sentence_count']
    profile = profile.groupby(['reviewerID', 'asin', 'overall', 'aspect'])['total_sentiment'].sum().reset_index()
    profile['aspect_sentiment'] = profile['aspect'].map(str) + ':' + profile['total_sentiment'].map(str)
    profile = profile.groupby(['reviewerID', 'asin', 'overall'])['aspect_sentiment'].apply(list).reset_index()
    profile['aspect_sentiment'] = profile['aspect_sentiment'].apply(lambda x: ' '.join(x))
    profile['user_id'] = profile['reviewerID'].map(user2index)
    profile['item_id'] = profile['asin'].map(item2index)
  with open(path, 'w') as f:
    f.write(HEADER_ARFF_EFM)
    for i, r in tqdm(profile.iterrows(), desc='Save date to {}'.format(path)):
      f.write('{},{},{},{}\n'.format(r['user_id'], r['item_id'], r['overall'], r['aspect_sentiment']))

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  input_dir = args.indir
  train = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
  # test = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))
  users = list(train['reviewerID'])
  items = list(train['asin'])

  save_dict(users, os.path.join(args.out, USER_DICT_FILENAME))
  save_dict(items, os.path.join(args.out, ITEM_DICT_FILENAME))

  item2index = load_dict(os.path.join(args.out, ITEM_DICT_FILENAME))
  user2index = load_dict(os.path.join(args.out, USER_DICT_FILENAME))

  export_arff(train, user2index, item2index, os.path.join(args.out, EFM_ARFF_FILENAME))
  export_arff(pd.DataFrame(), user2index, item2index, os.path.join(args.out, EFM_ARFF_TEST_FILENAME))

if __name__ == '__main__':
  main(parse_args())
import os
import re
import argparse
import pandas as pd
from tqdm import tqdm
from util import readline, readline_gzip, parse_sentence
from collections import Counter

PROFILE_DUMP_FILENAME = 'profile.dump.csv'

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  return parser.parse_args()

def profile_parser(path, sentiment=1):
  columns = ['reviewerID','asin','overall', 'unixTimeReview', 'aspect_pos', 'aspect', 'opinion_pos', 'opinion','sentence', 'sentence_len', 'sentence_count', 'sentiment']
  df = pd.DataFrame(columns=columns)
  record = {'sentiment': sentiment}
  cur_product = None
  cur_aspect = None
  cur_opinion = None
  readline_f = readline_gzip if os.path.splitext(path)[1] == '.gz' else readline
  for line in tqdm(readline_f(path), desc=path):
    tokens = line.split('\t')
    if tokens[0] == 'e':
      cur_product = tokens[2].strip()
      user_id, item_id, rating, unixTimeReview = parse_review_id(cur_product)
      record.update({'reviewerID': user_id, 'asin': item_id, 'overall': rating, 'unixTimeReview': unixTimeReview})
    elif tokens[0] == 'f':
      cur_aspect = tokens[2].strip()
    elif tokens[0] == 'o':
      cur_opinion = tokens[3].strip()
    elif tokens[0] == 'c':
      sentence = tokens[4].strip()
      match = re.search(r"\((\d+)\)$", sentence)
      sentence_count = int(float(match.group(1))) if match else 1
      sentence = re.sub(r"\(\d+\)$", "", sentence).strip().lower()
      record.update({'sentence': sentence, 'sentence_count': sentence_count})
      sentence, sentence_len, opinion_pos, opinion, aspect_pos, aspect = parse_sentence(sentence, cur_opinion, cur_aspect)
      record.update({'sentence': sentence, 'sentence_len': sentence_len, 'sentence_count': sentence_count, 'opinion_pos': opinion_pos, 'opinion': opinion, 'aspect_pos': aspect_pos, 'aspect': aspect})
      df = df.append(record, ignore_index=True)
  return df

def parse_review_id(review_id):
  tokens = review_id.split('-')
  user_id, item_id, overall_rating, unixTimeReview = tokens[0], tokens[1], tokens[2], tokens[3]
  return user_id, item_id, overall_rating, unixTimeReview

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  pos_profile = profile_parser(args.pos_profile_file, 1)
  neg_profile = profile_parser(args.neg_profile_file, -1)
  profile = pd.concat([pos_profile, neg_profile])
  profile.to_csv(os.path.join(args.out, PROFILE_DUMP_FILENAME), index=False)

if __name__ == '__main__':
  main(parse_args())
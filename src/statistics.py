import os
import argparse
import pandas as pd
from tqdm import tqdm
from util import readline, readline_gzip
from collections import Counter

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  parser.add_argument('-sf', '--stop_feature_file', type=str, default='data/stop.feature')
  parser.add_argument('-so', '--stop_opinion_file', type=str, default='data/stop.opinion')
  return parser.parse_args()

def profile_parser(path, sentiment=1):
  columns = ['reviewerID','asin','overall','feature','opinion','sentence', 'sentiment']
  df = pd.DataFrame(columns=columns)
  record = {'reviewerID': None, 'asin': None, 'overall': None, 'feature': None, 'opinion': None, 'sentence': None, 'sentiment': sentiment}
  cur_product = None
  cur_feature = None
  cur_opinion = None
  readline_f = readline_gzip if os.path.splitext(path)[1] == '.gz' else readline
  for line in tqdm(readline_f(path), desc=path):
    tokens = line.split('\t')
    if tokens[0] == 'e':
      cur_product = tokens[2].strip()
      user_id, item_id, rating = parse_review_id(cur_product)
      record['reviewerID'] = user_id
      record['asin'] = item_id
      record['overall'] = rating
    elif tokens[0] == 'f':
      cur_feature = tokens[2].strip()
      record['feature'] = cur_feature
    elif tokens[0] == 'o':
      cur_opinion = tokens[3].strip()
      record['opinion'] = cur_opinion
    elif tokens[0] == 'c':
      sentence = tokens[4].strip()
      record['sentence'] = sentence
      df = df.append(record, ignore_index=True)
  return df

def parse_review_id(review_id):
  tokens = review_id.split('-')
  user_id, item_id, overall_rating = tokens[0], tokens[1], tokens[2]
  return user_id, item_id, overall_rating

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)

  pos_profile = profile_parser(args.pos_profile_file, 1)
  neg_profile = profile_parser(args.neg_profile_file, -1)

  stop_features = list(pd.read_csv(args.stop_feature_file, header=None)[0])
  stop_opinions = list(pd.read_csv(args.stop_opinion_file, header=None)[0])
  profile = pd.concat([pos_profile, neg_profile])
  profile = profile[(~profile['feature'].isin(stop_features) & ~profile['opinion'].isin(stop_opinions))]  # filter out records with stop feature/opinion
  # profile.to_csv(os.path.join(args.out, 'profile.csv'), index=False)
  feature_counts = Counter(list(profile['feature']))
  accum_feature = []
  opinions = set(profile['opinion'])
  opinion_coverage = pd.DataFrame(columns=['n_feature', 'n_opinion', 'coverage', 'cur_feature'])
  for i in range(len(feature_counts)):
    feature, count = feature_counts.most_common()[i]
    accum_feature.append(feature)
    covered_opinion_count = len(set(profile[profile['feature'].isin(accum_feature)]['opinion']))
    opinion_coverage = opinion_coverage.append({'n_feature': len(accum_feature), 'n_opinion': covered_opinion_count, 'coverage': 1. * covered_opinion_count / len(opinions), 'cur_feature': feature}, ignore_index=True)
  opinion_coverage.to_csv(os.path.join(args.out, 'opinion_coverage.csv'))
  cover90len = len(opinion_coverage[opinion_coverage['coverage'] < .9]) + 1
  print(cover90len, 'top features cover >=90 percents opinions. Total # features', len(feature_counts))
if __name__ == '__main__':
  main(parse_args())
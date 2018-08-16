import os
import re
import argparse
import pandas as pd
from tqdm import tqdm
from collections import Counter

COVERAGE_FILENAME = 'profile.coverage'
EXPORT_PROFILE_FILENAME = 'profile.csv'
PROFILE_INFO_FILENAME = 'profile.info'

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', type=str, default='dist/profile.dump.csv', help='Dump profile file')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-mc', '--min_coverage_ratio', type=float, default=0.9)
  parser.add_argument('-mu', '--min_user_review_num', type=int, default=1)
  parser.add_argument('-mi', '--min_item_review_num', type=int, default=1)
  parser.add_argument('-sf', '--stop_aspect_file', type=str, default='data/stop.aspect')
  parser.add_argument('-so', '--stop_opinion_file', type=str, default='data/stop.opinion')
  return parser.parse_args()

def get_filtered_out_users_and_items(args, profile):
  user_item = profile.groupby(['reviewerID', 'asin', 'unixTimeReview'])['reviewerID', 'asin', 'unixTimeReview'].nunique().drop(columns=['reviewerID', 'asin', 'unixTimeReview']).reset_index()
  user_review_counts = user_item.groupby(['reviewerID']).count().reset_index()
  filtered_out_users = list(user_review_counts[(user_review_counts['asin'] < args.min_user_review_num)]['reviewerID'])
  item_review_counts = user_item.groupby(['asin']).count().reset_index()
  filtered_out_items = list(item_review_counts[(item_review_counts['reviewerID'] < args.min_item_review_num)]['asin'])
  return filtered_out_users, filtered_out_items

def filtering_reviews(args, profile):
  aspect_counts = Counter(list(profile['aspect']))
  opinion_counts = Counter(list(profile['opinion']))
  n_aspect = len(aspect_counts)
  n_opinion = len(opinion_counts)

  stop_flag = False
  accum_aspect = []
  top_covered_aspect = []
  aspect_opinion_coverage = pd.DataFrame(columns=['n_aspect', 'n_opinion', 'coverage', 'cur_aspect'])
  for i in tqdm(range(len(aspect_counts)), desc='Calculating opinions coverage by top aspects'):
    aspect, count = aspect_counts.most_common()[i]
    accum_aspect.append(aspect)
    covered_opinion_count = len(set(profile[profile['aspect'].isin(accum_aspect)]['opinion']))
    coveraged = 1. * covered_opinion_count / n_opinion
    aspect_opinion_coverage = aspect_opinion_coverage.append({'n_aspect': len(accum_aspect), 'n_opinion': covered_opinion_count, 'coverage': coveraged, 'cur_aspect': aspect}, ignore_index=True)
    if coveraged > args.min_coverage_ratio and not stop_flag:
      top_covered_aspect = accum_aspect
      stop_flag = True

  return profile[(profile['aspect'].isin(top_covered_aspect))], aspect_opinion_coverage

def main(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  stop_aspects = list(pd.read_csv(args.stop_aspect_file, header=None)[0])
  stop_aspects += ["_".join(a.split(" ")) for a in stop_aspects if len(a.split(" ")) > 1]
  stop_opinions = list(pd.read_csv(args.stop_opinion_file, header=None)[0])
  stop_opinions += ["_".join(o.split(" ")) for o in stop_opinions if len(o.split(" ")) > 1]
  profile = pd.read_csv(args.input)
  profile = profile[(~profile['aspect'].isin(stop_aspects) & ~profile['opinion'].isin(stop_opinions))]  # filter out records with stop aspect/opinion
  profile = profile[(profile['opinion_pos'].notnull() & profile['aspect_pos'].notnull())]
  profile_info = open(os.path.join(args.out, PROFILE_INFO_FILENAME), 'w')
  profile_info.write('# users: {}\n'.format(len(set(profile['reviewerID']))))
  profile_info.write('# items: {}\n'.format(len(set(profile['asin']))))
  profile_info.write('# aspects: {}\n'.format(len(set(profile['aspect']))))
  profile_info.write('# opinions: {}\n'.format(len(set(profile['opinion']))))
  profile_info.write('Min opinion coverage ratio: {}\n'.format(args.min_coverage_ratio))
  profile_info.write('Min number of user reviews: {}\n'.format(args.min_user_review_num))
  profile_info.write('Min number of item reviews: {}\n'.format(args.min_item_review_num))

  filtered_out_users, filtered_out_items = get_filtered_out_users_and_items(args, profile)

  count = 0
  while True:
    count += 1
    print('Filtering iteration #%d' % count)
    profile = profile[(~profile['reviewerID'].isin(filtered_out_users) & ~profile['asin'].isin(filtered_out_items))] # filter out user & item have less than minimum number of reviews thredhold
    profile_temp, coveraged_df = filtering_reviews(args, profile)
    filtered_out_users, filtered_out_items = get_filtered_out_users_and_items(args, profile_temp)
    if not filtered_out_users and not filtered_out_items:
      profile = profile_temp
      coveraged_df.to_csv(os.path.join(args.out, COVERAGE_FILENAME))
      break
  profile.to_csv(os.path.join(args.out, EXPORT_PROFILE_FILENAME), index=False)

  profile_info.write('# filtered users: {}\n'.format(len(set(profile['reviewerID']))))
  profile_info.write('# filtered items: {}\n'.format(len(set(profile['asin']))))
  profile_info.write('# filtered aspects: {}\n'.format(len(set(profile['aspect']))))
  profile_info.write('# filtered opinions: {}\n'.format(len(set(profile['opinion']))))
  profile_info.close()

if __name__ == '__main__':
  main(parse_args())
import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm
from defs import SPLITTED_DIR, SPLITTED_TRAIN_FILE, SPLITTED_VALIDATION_FILE, SPLITTED_TEST_FILE

SPLITTED_INFO_FILENAME = 'split.info'

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/profile.csv', help='Input file')
  parser.add_argument('-o', '--out', default='dist', help='Ouput directory')
  parser.add_argument('-rv', '--ratio_validation', type=float, default=.1, help='Validation set ratio')
  parser.add_argument('-rt', '--ratio_test', type=float, default=.1, help='Test set ratio')
  args = parser.parse_args()
  print('Input file:', args.input)
  assert(args.ratio_test > 0 and args.ratio_validation > 0 and 1. - args.ratio_test - args.ratio_validation > 0)
  print('Split ratio:', round(1 - args.ratio_validation - args.ratio_test, 2), args.ratio_validation, args.ratio_test)
  print('')
  return args

def main():
  args = parse_arguments()
  splitted_path = os.path.join(args.out, SPLITTED_DIR)
  if not os.path.exists(splitted_path):
    os.makedirs(splitted_path)

  profile = pd.read_csv(args.input)
  users = set(profile['reviewerID'])
  test = pd.DataFrame(columns=list(profile))
  validation = pd.DataFrame(columns=list(profile))
  train = pd.DataFrame(columns=list(profile))
  profile['id'] = profile['reviewerID'].map(str) + '-' + profile['asin'].map(str) + '-' + profile['unixTimeReview'].map(str)
  for user in tqdm(users, 'Splitting by users'):
    user_reviews = profile[profile['reviewerID'] == user].groupby(['reviewerID', 'asin', 'unixTimeReview', 'id'])['reviewerID', 'asin', 'unixTimeReview', 'id'].nunique().drop(columns=['reviewerID', 'asin', 'unixTimeReview', 'id']).reset_index().sort_values(by=['unixTimeReview'], ascending=False).reset_index(drop=True)
    review_counts = user_reviews.groupby(['reviewerID']).count().loc[user]['asin']
    num_test = int(args.ratio_test * review_counts)
    num_validation = int(args.ratio_validation * review_counts)
    test = test.append(profile[profile['id'].isin(list(user_reviews[0:num_test]['id']))])
    validation = validation.append(profile[profile['id'].isin(list(user_reviews[num_test:num_test+num_validation]['id']))])
    train = train.append(profile[profile['id'].isin(list(user_reviews[num_test+num_validation:]['id']))])

  users, items = list(train['reviewerID']), list(train['asin'])
  with open(os.path.join(args.out, SPLITTED_INFO_FILENAME), 'w') as f:
    f.write('count_by,n_train,n_validation,n_test\n')
    f.write('%s,%d,%d,%d\n' % ('n_sentence', len(train), len(validation), len(test)))
    f.write('%s,%d,%d,%d\n' % ('n_review', len(set(train['id'])), len(set(validation['id'])), len(set(test['id']))))

  test[(test['reviewerID'].isin(users) & test['asin'].isin(items))].drop(columns=['id']).to_csv(os.path.join(args.out, SPLITTED_TEST_FILE), index=False)
  validation[(validation['reviewerID'].isin(users) & validation['asin'].isin(items))].drop(columns=['id']).to_csv(os.path.join(args.out, SPLITTED_VALIDATION_FILE), index=False)
  train.drop(columns=['id']).to_csv(os.path.join(args.out, SPLITTED_TRAIN_FILE), index=False)

if __name__ == '__main__':
  main()
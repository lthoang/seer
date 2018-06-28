import os
import sys
import numpy as np
from nltk.tokenize import word_tokenize
from math import exp
from util import readline, readline_gzip, save_dict, load_dict, save_count, parse_sentence
from efm_output_parser import EfmOuputParser
import argparse
from tqdm import tqdm
import re
import json
import csv
from defs import EFM_ARFF_FILENAME, ASPECT_COUNTS_FILENAME, OPINION_COUNTS_FILENAME, WORD_COUNTS_FILENAME, TEST_FILENAME, TRAIN_FILENAME, USER_DICT_FILENAME, ITEM_DICT_FILENAME

def profile_parser(path, review_ids):
  results = {}
  cur_product = None
  cur_feature = None
  cur_opinion = None
  is_skip = False
  for line in tqdm(readline(path), desc=path):
    tokens = line.split('\t')
    if tokens[0] != 'e' and is_skip == True: continue
    if tokens[0] == 'e':
      cur_product = tokens[2].strip()
      if cur_product not in review_ids:
        is_skip = True
        continue
      is_skip = False
      if cur_product not in results.keys():
        results[cur_product] = {}
    elif tokens[0] == 'f':
      cur_feature = tokens[2].strip()
      if cur_feature not in results[cur_product].keys():
        results[cur_product][cur_feature] = {'opinions': {}, 'count': 0}
    elif tokens[0] == 'o':
      cur_opinion = tokens[3].strip()
      if cur_opinion not in results[cur_product][cur_feature]['opinions'].keys():
        results[cur_product][cur_feature]['opinions'][cur_opinion] = {'sentences': [], 'count': int(float(tokens[4]))}
      results[cur_product][cur_feature]['count'] += int(float(tokens[4]))
    elif tokens[0] == 'c':
      sentence = tokens[4].strip()
      match = re.search(r"\((\d+)\)$", sentence)
      sentence_count = int(float(match.group(1))) if match else 1
      sentence = re.sub(re.compile("(^| )({})".format(cur_opinion)), r"\1<o>\2</o>", sentence, 1)
      sentence = re.sub(re.compile("(^| )({})".format(cur_feature)), r"\1<f>\2</f>", sentence, 1)
      sentence = re.sub(re.compile("<o>{}</o>".format(cur_opinion)), "<o>{}</o>".format("_".join(cur_opinion.split(" "))), sentence)
      sentence = re.sub(re.compile("<f>{}</f>".format(cur_feature)), "<f>{}</f>".format("_".join(cur_feature.split(" "))), sentence)
      sentence = re.sub(r"(<\w?>[ \w]+)(</\w?>)([-\w]+)", r"\1\3\2", sentence)
      sentence = re.sub(r"\(\d+\)$", "", sentence).strip().lower()
      sentence, sentence_len, opinion_pos, opinion, aspect_pos, aspect = parse_sentence(sentence)
      results[cur_product][cur_feature]['opinions'][cur_opinion]['sentences'].append({'opinion_pos': opinion_pos, 'opinion': opinion, 'aspect_pos': aspect_pos, 'aspect': aspect, 'sentence': sentence, 'sentence_len': sentence_len, 'count': sentence_count})
  return results

def get_review_ids(path, ids):
  xreadline = readline_gzip if os.path.splitext(path)[1] == '.gz' else readline
  for line in tqdm(xreadline(path), desc='Get review ids from file: {}'.format(path)):
    record = json.loads(line)
    ids.append('-'.join([record['reviewerID'], record['asin'], str(record['overall'])]))
  return ids

def parse_review_id(review_id):
  tokens = review_id.split('-')
  user_id, item_id, overall_rating = tokens[0], tokens[1], tokens[2]
  return user_id, item_id, overall_rating

def parse_ids(review_ids, user_ids=[], item_ids=[]):
  for review_id in tqdm(review_ids, desc='Parse review ids'):
    user_id, item_id, _ = parse_review_id(review_id)
    user_ids.append(user_id)
    item_ids.append(item_id)
  return user_ids, item_ids

def json_dump(json_content, path):
  with open(path, 'w') as f: json.dump(json_content, f)

HEADER_ARFF_EFM = "\
@RELATION user-item\n\n\
@ATTRIBUTE user NUMERIC\n\
@ATTRIBUTE item NUMERIC\n\
@ATTRIBUTE rating NUMERIC\n\
@ATTRIBUTE feature-sentiment STRING\n\n\
@DATA\n"

def to_arff(pos_profile, neg_profile):
  '''
  Transform profile data into input data of EFM algorithm of 'librec' library
  '''
  data = {}
  pos_data = to_user_item_aspect_sentiment(pos_profile, 1)
  neg_data = to_user_item_aspect_sentiment(neg_profile, -1)
  for key, value in tqdm(pos_data.items(), desc='Transform pos profile to arff'):
    if key not in data.keys():
      data[key] = value
    else:
      for feature, count in value['feature_sentiment'].items():
        if feature not in data[key]['feature_sentiment'].keys():
          data[key]['feature_sentiment'][feature] = {'count': 0, 'total': 0}
        data[key]['feature_sentiment'][feature]['count'] += value['feature_sentiment'][feature]['count']
        data[key]['feature_sentiment'][feature]['total'] += value['feature_sentiment'][feature]['total']
  for key, value in tqdm(neg_data.items(), desc='Transform neg profile to arff'):
    if key not in data.keys():
      data[key] = value
    else:
      for feature, count in value['feature_sentiment'].items():
        if feature not in data[key]['feature_sentiment'].keys():
          data[key]['feature_sentiment'][feature] = {'count': 0, 'total': 0}
        data[key]['feature_sentiment'][feature]['count'] += value['feature_sentiment'][feature]['count']
        data[key]['feature_sentiment'][feature]['total'] += value['feature_sentiment'][feature]['total']
  return data

def export_arff(arff_data, user2index, item2index, output_dir, filename='efm.arff'):
  with open(os.path.join(output_dir, filename), 'w') as f:
    f.write(HEADER_ARFF_EFM)
    for item in tqdm(arff_data.values(), desc='Exporting efm.arff'):
      u_id, i_id, rating = user2index[item['user_id']], item2index[item['item_id']], item['overall']
      feature_sentiment = ' '.join(['{}:{}'.format('_'.join(k.split()), v['total'] * 1. / v['count']) for k, v in item['feature_sentiment'].items()])
      f.write('{},{},{},{}\n'.format(u_id, i_id, rating, feature_sentiment))

def to_user_item_aspect_sentiment(profile, sentiment=1):
  results = {}
  for key, value in profile.items():
    user_id, item_id, overall_rating = parse_review_id(key)
    item = {'user_id': user_id, 'item_id': item_id, 'overall': overall_rating, 'feature_sentiment': {}}
    for feature, opinions in value.items():
      if feature not in item['feature_sentiment'].keys():
        item['feature_sentiment'][feature] = {'count': 0, 'total': 0}
      item['feature_sentiment'][feature]['count'] += opinions['count']
      item['feature_sentiment'][feature]['total'] += sentiment * opinions['count']
    results[key] = item
  return results

def export_csv(pos_profile, neg_profile, item2index, efm_parser, output_dir, filename='train.csv'):
  item_dict = efm_parser.item_dict
  aspect_dict = efm_parser.feature_dict
  estimated_Y = efm_parser.getEstimatedY()

  with open(os.path.join(output_dir, filename), 'w') as f:
    fieldnames = ['reviewerID', 'asin', 'overall', 'score', 'aspect_pos', 'aspect', 'opinion_pos', 'opinion', 'sentence', 'sentence_len', 'count']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for k, v in tqdm(pos_profile.items(), desc='Export sentences from pos profile to {}'.format(filename)):
      user_id, item_id, overall_rating = parse_review_id(k)
      record = {'reviewerID': user_id, 'asin': item_id, 'overall': overall_rating}
      for aspect, opinions in v.items():
        try:
          score = estimated_Y[item_dict[item2index[item_id]]][int(aspect_dict['_'.join(aspect.split())])]
        except:
          print(sys.exc_info())
          score = None
        record['score'] = score
        for opinion, sentences in opinions['opinions'].items():
          for item in sentences['sentences']:
            record.update(item)
            writer.writerow(record)
    for k, v in tqdm(neg_profile.items(), desc='Export sentences from neg profile to {}'.format(filename)):
      user_id, item_id, overall_rating = parse_review_id(k)
      record = {'reviewerID': user_id, 'asin': item_id, 'overall': overall_rating}
      for aspect, opinions in v.items():
        try:
          score = estimated_Y[item_dict[item2index[item_id]]][int(aspect_dict['_'.join(aspect.split())])]
        except:
          print(sys.exc_info())
          score = None
        record['score'] = score
        for opinion, sentences in opinions['opinions'].items():
          for item in sentences['sentences']:
            record.update(item)
            writer.writerow(record)

def export_count(path, output_dir):
  with open(path, 'r') as f:
    reader = csv.DictReader(f)
    aspects = []
    opinions = []
    words = []
    for row in reader:
      aspects += [row['aspect']]
      opinions += [row['opinion']]
      words += row['sentence'].split()
    save_count(words, os.path.join(output_dir, WORD_COUNTS_FILENAME))
    save_count(aspects, os.path.join(output_dir, ASPECT_COUNTS_FILENAME))
    save_count(opinions, os.path.join(output_dir, OPINION_COUNTS_FILENAME))

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-t', '--task', type=str, default='dic', choices=['all', 'dic', 'efm', 'tc'])
  parser.add_argument('-d', '--data', type=str, default='data/raw/train.json.gz')
  parser.add_argument('-td', '--test_data', type=str, default='data/raw/test.json.gz')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_exported_result')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  return parser.parse_args()

def main():
  args = parse_args()

  if not os.path.exists(args.out):
    os.makedirs(args.out)

  review_ids = get_review_ids(args.data, [])
  user_ids, item_ids = parse_ids(review_ids)
  test_reviews_ids = get_review_ids(args.test_data, [])
  filtered_test_review_ids = []
  for review_id in tqdm(test_reviews_ids, ascii=True, desc='Filter review ids'):
    u_id, i_id, _ = parse_review_id(review_id)
    if u_id in user_ids and i_id in item_ids:
      filtered_test_review_ids.append(review_id)

  pos_profile = profile_parser(args.pos_profile_file, review_ids)
  # json_dump(pos_profile, os.path.join(args.out, 'pos_profile.json'))
  neg_profile = profile_parser(args.neg_profile_file, review_ids)
  # json_dump(neg_profile, os.path.join(args.out, 'neg_profile.json'))

  test_pos_profile = profile_parser(args.pos_profile_file, filtered_test_review_ids)
  test_neg_profile = profile_parser(args.neg_profile_file, filtered_test_review_ids)

  if args.task == 'dic':
    save_dict(user_ids, os.path.join(args.out, USER_DICT_FILENAME))
    save_dict(item_ids, os.path.join(args.out, ITEM_DICT_FILENAME))

  # load dic
  item2index = load_dict(os.path.join(args.out, ITEM_DICT_FILENAME))
  user2index = load_dict(os.path.join(args.out, USER_DICT_FILENAME))

  efm_data = to_arff(pos_profile, neg_profile)

  if args.task == 'efm' or args.task == 'all':
    export_arff(efm_data, user2index, item2index, args.out)

  if args.task == 'tc' or args.task == 'all':
    efm_parser = EfmOuputParser(args.efm_dir)
    test_efm_data = to_arff(test_pos_profile, test_neg_profile)
    export_csv(pos_profile, neg_profile, item2index, efm_parser, args.out, TRAIN_FILENAME)
    export_csv(test_pos_profile, test_neg_profile, item2index, efm_parser, args.out, TEST_FILENAME)
    export_count(os.path.join(args.out, TRAIN_FILENAME), args.out)

if __name__ == '__main__':
  main()
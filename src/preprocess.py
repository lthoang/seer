import os
import sys
import numpy as np
import multiprocessing as mp
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer
from math import exp
from util import readline, readline_gzip, save_dict, load_dict, save_count, parse_sentence, dump_json
from efm_output_parser import EfmOutputParser
import argparse
from tqdm import tqdm
import pandas as pd
import re
import json
import csv
from defs import EFM_ARFF_FILENAME, ASPECT_COUNTS_FILENAME, OPINION_COUNTS_FILENAME, WORD_COUNTS_FILENAME, TEST_FILENAME, VALIDATION_FILENAME, TRAIN_FILENAME, USER_DICT_FILENAME, ITEM_DICT_FILENAME, DATA_FIELD_NAMES, SPLITTED_TRAIN_FILE, SPLITTED_VALIDATION_FILE, SPLITTED_TEST_FILE

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-t', '--task', type=str, default='dic', choices=['dic', 'efm', 'tc'])
  parser.add_argument('-i', '--indir', type=str, default='data/raw/merged')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_exported_result')
  return parser.parse_args()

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

def get_review_ids(df):
  df['reviewID'] = df['reviewerID'].map(str) + '-' + df['asin'].map(str) + '-' + df['overall'].map(str)
  return set(df['reviewID'])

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

def json_load(path):
  json_content = {}
  with open(path, 'r') as f:
    json_content = json.load(f)
  return json_content

HEADER_ARFF_EFM = "\
@RELATION user-item\n\n\
@ATTRIBUTE user NUMERIC\n\
@ATTRIBUTE item NUMERIC\n\
@ATTRIBUTE rating NUMERIC\n\
@ATTRIBUTE feature-sentiment STRING\n\n\
@DATA\n"

def to_arff(pos_profile_path, neg_profile_path):
  '''
  Transform profile data into input data of EFM algorithm of 'librec' library
  '''
  pos_profile = json_load(pos_profile_path)
  neg_profile = json_load(neg_profile_path)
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
    for item in tqdm(arff_data.values(), desc='Exporting {}'.format(filename)):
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

def get_text_completion_data(pos_profile_path, neg_profile_path, item2index, efm_parser):
  pos_profile = json_load(pos_profile_path)
  neg_profile = json_load(neg_profile_path)
  item_dict = efm_parser.item_dict
  aspect_dict = efm_parser.feature_dict
  estimated_Y = efm_parser.getEstimatedY()
  stemmer = PorterStemmer()

  text_completion_df = pd.DataFrame(columns=DATA_FIELD_NAMES)
  for k, v in tqdm(pos_profile.items(), desc='Extract data from pos profile'):
    user_id, item_id, overall_rating = parse_review_id(k)
    record = {'reviewerID': user_id, 'asin': item_id, 'overall': overall_rating}
    for aspect, opinions in v.items():
      aspect = '_'.join(aspect.split()) if '_'.join(aspect.split()) in aspect_dict else stemmer.stem(aspect)
      try:
        score = estimated_Y[item_dict[str(item2index[item_id])]][aspect_dict[aspect]]
        record['score'] = score
        for opinion, sentences in opinions['opinions'].items():
          for item in sentences['sentences']:
            record.update(item)
            text_completion_df = text_completion_df.append(record, ignore_index=True)
      except:
        print(sys.exc_info())
  for k, v in tqdm(neg_profile.items(), desc='Extract data from neg profile'):
    user_id, item_id, overall_rating = parse_review_id(k)
    record = {'reviewerID': user_id, 'asin': item_id, 'overall': overall_rating}
    for aspect, opinions in v.items():
      aspect = '_'.join(aspect.split()) if '_'.join(aspect.split()) in aspect_dict else stemmer.stem(aspect)
      try:
        score = estimated_Y[item_dict[str(item2index[item_id])]][aspect_dict[aspect]]
        record['score'] = score
        for opinion, sentences in opinions['opinions'].items():
          for item in sentences['sentences']:
            record.update(item)
            text_completion_df = text_completion_df.append(record, ignore_index=True)
      except:
        print(sys.exc_info())
  return text_completion_df

def export_count(path, output_dir):
  with open(path, 'r') as f:
    reader = csv.DictReader(f)
    aspects = []
    opinions = []
    words = []
    for row in tqdm(reader, desc='Getting words'):
      words += row['sentence'].split()
      if row['aspect']: aspects += [row['aspect']]
      if row['opinion']: opinions += [row['opinion']]
    save_count(words, os.path.join(output_dir, WORD_COUNTS_FILENAME))
    save_count(aspects, os.path.join(output_dir, ASPECT_COUNTS_FILENAME))
    save_count(opinions, os.path.join(output_dir, OPINION_COUNTS_FILENAME))

def dump_json_profile(profile_filename, output_path, review_ids):
  profile = profile_parser(profile_filename, review_ids)
  dump_json(profile, output_path)

def main():
  args = parse_args()

  if not os.path.exists(args.out):
    os.makedirs(args.out)

  input_dir = args.indir
  train_df = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
  user_ids = list(train_df['reviewerID'])
  item_ids = list(train_df['asin'])

  val_df = pd.read_csv(os.path.join(input_dir, SPLITTED_VALIDATION_FILE))
  val_df = val_df[(val_df['reviewerID'].isin(user_ids) & val_df['asin'].isin(item_ids))]
  test_df = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))
  test_df = test_df[(test_df['reviewerID'].isin(user_ids) & test_df['asin'].isin(item_ids))]

  train_review_ids = get_review_ids(train_df)
  val_review_ids = get_review_ids(val_df)
  test_review_ids = get_review_ids(test_df)

  train_pos_profile_path = os.path.join(args.out, 'train_pos_profile.json')
  train_neg_profile_path = os.path.join(args.out, 'train_neg_profile.json')
  val_pos_profile_path = os.path.join(args.out, 'val_pos_profile.json')
  val_neg_profile_path = os.path.join(args.out, 'val_neg_profile.json')
  test_pos_profile_path = os.path.join(args.out, 'test_pos_profile.json')
  test_neg_profile_path = os.path.join(args.out, 'test_neg_profile.json')
  if args.task == 'dic':
    save_dict(user_ids, os.path.join(args.out, USER_DICT_FILENAME))
    save_dict(item_ids, os.path.join(args.out, ITEM_DICT_FILENAME))
    mp.Process(target=dump_json_profile, args=(args.pos_profile_file, train_pos_profile_path, train_review_ids)).start()
    mp.Process(target=dump_json_profile, args=(args.neg_profile_file, train_neg_profile_path, train_review_ids)).start()
    mp.Process(target=dump_json_profile, args=(args.pos_profile_file, val_pos_profile_path, val_review_ids)).start()
    mp.Process(target=dump_json_profile, args=(args.neg_profile_file, val_neg_profile_path, val_review_ids)).start()
    mp.Process(target=dump_json_profile, args=(args.pos_profile_file, test_pos_profile_path, test_review_ids)).start()
    mp.Process(target=dump_json_profile, args=(args.neg_profile_file, test_neg_profile_path, test_review_ids)).start()
    return

  # load dic
  item2index = load_dict(os.path.join(args.out, ITEM_DICT_FILENAME))
  user2index = load_dict(os.path.join(args.out, USER_DICT_FILENAME))

  if args.task == 'efm':
    efm_data = to_arff(train_pos_profile_path, train_neg_profile_path)
    mp.Process(target=export_arff, args=(efm_data, user2index, item2index, args.out)).start()
    mp.Process(target=export_arff, args=({}, user2index, item2index, args.out, 'efm.test.arff')).start()
  elif args.task == 'tc':
    efm_parser = EfmOutputParser(args.efm_dir)
    train = get_text_completion_data(train_pos_profile_path, train_neg_profile_path, item2index, efm_parser)
    train.to_csv(os.path.join(args.out, TRAIN_FILENAME), index=False)
    validation = get_text_completion_data(val_pos_profile_path, val_neg_profile_path, item2index, efm_parser)
    validation.to_csv(os.path.join(args.out, VALIDATION_FILENAME), index=False)
    test = get_text_completion_data(test_pos_profile_path, test_neg_profile_path, item2index, efm_parser)
    test.to_csv(os.path.join(args.out, TEST_FILENAME), index=False)
    export_count(os.path.join(args.out, TRAIN_FILENAME), args.out)

if __name__ == '__main__':
  main()
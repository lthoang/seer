import os
import sys
from util import readline, readline_gzip, save_dict, load_dict
from efm_output_parser import EfmOuputParser
import argparse
from tqdm import tqdm
import re
import json
import csv

def profile_parser(path, review_ids):
  results = {}
  cur_product = None
  cur_feature = None
  cur_opinion = None
  is_skip = False
  for line in tqdm(readline(path)):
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
      match = re.search(r"\((\d+)\)", sentence)
      sentence_count = int(float(match.group(1))) if match else 1
      sentence = re.sub(re.compile("(^| )({})".format(cur_opinion)), r"\1<o>\2</o>", sentence, 1)
      sentence = re.sub(re.compile("(^| )({})".format(cur_feature)), r"\1<f>\2</f>", sentence, 1)
      sentence = re.sub(re.compile("<o>{}</o>".format(cur_opinion)), "<o>{}</o>".format("_".join(cur_opinion.split(" "))), sentence)
      sentence = re.sub(re.compile("<f>{}</f>".format(cur_feature)), "<f>{}</f>".format("_".join(cur_feature.split(" "))), sentence)
      sentence = re.sub(r"(<\w?>[ \w]+)(</\w?>)([-\w]+)", r"\1\3\2", sentence)
      sentence = re.sub(r"\(\d+\)$", "", sentence).strip()
      results[cur_product][cur_feature]['opinions'][cur_opinion]['sentences'] += [sentence] * sentence_count
  return results

def get_review_ids(path, review_ids=[]):
  xreadline = readline_gzip if os.path.splitext(path)[1] == '.gz' else readline
  for line in tqdm(xreadline(path)):
    record = json.loads(line)
    review_ids.append('-'.join([record['reviewerID'], record['asin'], str(record['overall'])]))
  return review_ids

def parse_review_id(review_id):
  tokens = review_id.split('-')
  user_id, item_id, overall_rating = tokens[0], tokens[1], tokens[2]
  return user_id, item_id, overall_rating

def parse_ids(review_ids, user_ids=[], item_ids=[]):
  for review_id in review_ids:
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

def export_arff(pos_profile, neg_profile, user2index, item2index, output_dir, filename='efm.arff'):
  '''
  Transform profile data into input data of EFM algorithm of 'librec' library
  '''
  data = {}
  pos_data = to_user_item_aspect_sentiment(pos_profile, 1)
  neg_data = to_user_item_aspect_sentiment(neg_profile, -1)
  for key, value in pos_data.items():
    if key not in data.keys():
      data[key] = value
    else:
      for feature, count in value['feature_sentiment'].items():
        if feature not in data[key]['feature_sentiment'].keys():
          data[key]['feature_sentiment'][feature] = 0
        data[key]['feature_sentiment'][feature] += value['feature_sentiment'][feature]
  for key, value in neg_data.items():
    if key not in data.keys():
      data[key] = value
    else:
      for feature, count in value['feature_sentiment'].items():
        if feature not in data[key]['feature_sentiment'].keys():
          data[key]['feature_sentiment'][feature] = 0
        data[key]['feature_sentiment'][feature] += value['feature_sentiment'][feature]

  with open(os.path.join(output_dir, filename), 'w') as f:
    f.write(HEADER_ARFF_EFM)
    for item in tqdm(data.values()):
      u_id, i_id, rating = user2index[item['user_id']], item2index[item['item_id']], item['overall']
      feature_sentiment = ' '.join(['{}:{}'.format('_'.join(k.split()), v) for k, v in item['feature_sentiment'].items()])
      f.write('{},{},{},{}\n'.format(u_id, i_id, rating, feature_sentiment))

def to_user_item_aspect_sentiment(profile, sentiment=1):
  results = {}
  for key, value in profile.items():
    user_id, item_id, overall_rating = parse_review_id(key)
    item = {'user_id': user_id, 'item_id': item_id, 'overall': overall_rating, 'feature_sentiment': {}}
    for feature, opinions in value.items():
      if feature not in item['feature_sentiment'].keys():
        item['feature_sentiment'][feature] = 0
      item['feature_sentiment'][feature] += sentiment * opinions['count']
    results[key] = item
  return results

def export_context2vec(pos_profile, neg_profile, output_dir, filename='context2vec.sentences'):
  with open(os.path.join(output_dir, filename), 'w') as f:
    for k, v in tqdm(pos_profile.items()):
      for opinions in v.values():
        for opinion in opinions['opinions'].values():
          for sentence in opinion['sentences']:
            f.write(sentence + '\n')
    for k, v in tqdm(neg_profile.items()):
      for opinions in v.values():
        for opinion in opinions['opinions'].values():
          for sentence in opinion['sentences']:
            f.write(sentence + '\n')

def export_text_completion(pos_profile, neg_profile, item2index, efm_exported_dir, output_dir, filename='scored_sentences'):
  parser = EfmOuputParser(efm_exported_dir)
  aspect2index = parser.feature_dict
  item_aspect_quality = parser.item_feature_quality
  with open(os.path.join(output_dir, filename), 'w') as f:
    for k, v in tqdm(pos_profile.items()):
      _, item_id, _ = parse_review_id(k)
      for aspect, opinions in v.items():
        try:
          score = item_aspect_quality[str(item2index[item_id])][str(aspect2index['_'.join(aspect.split())])]
        except:
          print(sys.exc_info())
          score = 0
        for opinion in opinions['opinions'].values():
          for sentence in opinion['sentences']:
            f.write(str(score) + ' ' + sentence + '\n')
    for k, v in tqdm(neg_profile.items()):
      _, item_id, _ = parse_review_id(k)
      for aspect, opinions in v.items():
        try:
          score = item_aspect_quality[str(item2index[item_id])][str(aspect2index['_'.join(aspect.split())])]
        except:
          print(sys.exc_info())
          score = 0
        for opinion in opinions['opinions'].values():
          for sentence in opinion['sentences']:
            f.write(str(score) + ' ' + sentence + '\n')

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-t', '--task', type=str, default='dic', choices=['all', 'dic', 'efm', 'c2v', 'tc'])
  parser.add_argument('-d', '--data', type=str, default='data/raw/train.json.gz')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_exported_result')
  parser.add_argument('-o', '--out', type=str, default='dist/', help='Ouput directory')
  return parser.parse_args()

def main():
  args = parse_args()

  if not os.path.exists(args.out):
    os.makedirs(args.out)

  review_ids = get_review_ids(args.data)

  if args.task == 'dic':
    user_ids, item_ids = parse_ids(review_ids)
    save_dict(user_ids, os.path.join(args.out, 'user.dic'))
    save_dict(item_ids, os.path.join(args.out, 'item.dic'))
    return

  pos_profile = profile_parser(args.pos_profile_file, review_ids)
  neg_profile = profile_parser(args.neg_profile_file, review_ids)

  # load dic
  item2index = load_dict(os.path.join(args.out, 'item.dic'))
  user2index = load_dict(os.path.join(args.out, 'user.dic'))

  if args.task == 'all':
    export_arff(pos_profile, neg_profile, user2index, item2index, args.out)
    export_context2vec(pos_profile, neg_profile, args.out)
    export_text_completion(pos_profile, neg_profile, item2index, args.efm_dir, args.out)
  elif args.task == 'tc':
    export_text_completion(pos_profile, neg_profile, item2index, args.efm_dir, args.out)
  elif args.task == 'c2v':
    export_context2vec(pos_profile, neg_profile, args.out)
  elif args.task == 'efm':
    export_arff(pos_profile, neg_profile, user2index, item2index, args.out)

if __name__ == '__main__':
  main()
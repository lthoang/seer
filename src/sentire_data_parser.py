import os
import sys
import argparse
import re
from util import readline, readline_gzip, save_dict, to_dict
from tqdm import tqdm
import json
from efm_output_parser import EfmOuputParser

HEADER_ARFF_EFM = "\
@RELATION user-item\n\n\
@ATTRIBUTE user NUMERIC\n\
@ATTRIBUTE item NUMERIC\n\
@ATTRIBUTE rating NUMERIC\n\
@ATTRIBUTE feature-sentiment STRING\n\n\
@DATA\n"

class SentiresProfileParser():
  def __init__(self, data_path, pos_file_path, neg_file_path, efm_output_path='exported_model'):
    self.data_path = data_path
    self.pos_file_path = pos_file_path
    self.neg_file_path = neg_file_path
    self.review_ids = self._get_reivew_ids(self.data_path)
    self.pos_profile = self._parse(self.pos_file_path)
    self.neg_profile = self._parse(self.neg_file_path)
    self.user_ids, self.item_ids = self._get_ids(self.review_ids)
    self.efm_output_path = efm_output_path

  def _get_reivew_ids(self, data_path):
    review_ids = set()
    xreadline = readline_gzip if os.path.splitext(data_path)[1] == '.gz' else readline
    for line in tqdm(xreadline(data_path)):
      json_record = json.loads(line)
      review_ids.add('-'.join([json_record['reviewerID'], json_record['asin'], str(json_record['overall'])]))
    return review_ids

  def get_info(self):
    return {'pos_file': self.pos_file_path, 'neg_file': self.neg_file_path, 'output_dir': self.output_dir_path}
  
  def _parse(self, path):
    results = {}
    cur_product = None
    cur_feature = None
    cur_opinion = None
    for line in tqdm(readline(path)):
      tokens = line.split('\t')
      if tokens[0] == 'e':
        cur_product = tokens[2].strip()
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

  def _transform_to_efm_arff(self, review_ids={}):
    data = {}
    pos_data = self._transform_profile(self.pos_profile, 1)
    neg_data = self._transform_profile(self.neg_profile, -1)
    for key, value in pos_data.items():
      if key in review_ids:
        if key not in data.keys():
          data[key] = value
        else:
          for feature, count in value['feature_sentiment'].items():
            if feature not in data[key]['feature_sentiment'].keys():
              data[key]['feature_sentiment'][feature] = 0
            data[key]['feature_sentiment'][feature] += value['feature_sentiment'][feature]
    for key, value in neg_data.items():
      if key in review_ids:
        if key not in data.keys():
          data[key] = value
        else:
          for feature, count in value['feature_sentiment'].items():
            if feature not in data[key]['feature_sentiment'].keys():
              data[key]['feature_sentiment'][feature] = 0
            data[key]['feature_sentiment'][feature] += value['feature_sentiment'][feature]
    return data

  def _transform_to_context2vec_data(self, review_ids):
    data = []
    for k, v in self.pos_profile.items():
      if k not in review_ids: continue
      for opinions in v.values():
        for opinion in opinions['opinions'].values():
          data += opinion['sentences']
    for k, v in self.neg_profile.items():
      if k not in review_ids: continue
      for opinions in v.values():
        for opinion in opinions['opinions'].values():
          data += opinion['sentences']
    return data

  def _transform_profile(self, profile, sentiment=1):
    results = {}
    for key, value in profile.items():
      user_id, item_id, overall_rating = self._parse_key(key)
      item = {'user_id': user_id, 'item_id': item_id, 'overall': overall_rating, 'feature_sentiment': {}}
      for feature, opinions in value.items():
        if feature not in item['feature_sentiment'].keys():
          item['feature_sentiment'][feature] = 0
        item['feature_sentiment'][feature] += sentiment * opinions['count']
      results[key] = item
    return results

  def _parse_key(self, key):
    tokens = key.split('-')
    user_id, item_id, overall_rating = tokens[0], tokens[1], tokens[2]
    return user_id, item_id, overall_rating

  def _get_ids(self, review_ids):
    user_ids = set()
    item_ids = set()
    for key in review_ids:
      user_id, item_id, _ = self._parse_key(key)
      user_ids.add(user_id)
      item_ids.add(item_id)
    return user_ids, item_ids

  def export_arff(self, output_dir, filename='efm.arff'):
    '''
    Transform profile data into input data of EFM algorithm of 'librec' library
    '''
    efm_data = self._transform_to_efm_arff(self.review_ids)
    output_file_path = os.path.join(output_dir, filename)
    user_id2index = save_dict(self.user_ids, os.path.join(output_dir, 'user_ids.dic'))
    item_id2index = save_dict(self.item_ids, os.path.join(output_dir, 'item_ids.dic'))
    with open(output_file_path, 'w') as output_file:
      output_file.write(HEADER_ARFF_EFM)
      for item in tqdm(efm_data.values()):
        u_id, i_id, rating = user_id2index[item['user_id']], item_id2index[item['item_id']], item['overall']
        feature_sentiment = ' '.join(['{}:{}'.format('_'.join(k.split()), v) for k, v in item['feature_sentiment'].items()])
        output_file.write('{},{},{},{}\n'.format(u_id, i_id, rating, feature_sentiment))

  def export_context2vec(self, output_dir, filename='context2vec.sentences'):
    context2vec_data = self._transform_to_context2vec_data(self.review_ids)
    output_file_path = os.path.join(output_dir, filename)
    with open(output_file_path, 'w') as output_file:
      for sentence in tqdm(context2vec_data):
        output_file.write(sentence + '\n')

  def _transform_to_text_completion(self, reviews_ids):
    data = []
    parser = EfmOuputParser(self.efm_output_path)
    aspect2index = parser.feature_dict
    item_aspect_quality = parser.item_feature_quality
    item_id2index = to_dict(self.item_ids)
    for k, v in self.pos_profile.items():
      if k not in reviews_ids: continue
      _, item_id, _ = self._parse_key(k)
      for aspect, opinions in v.items():
        try:
          print(item_id2index[item_id], aspect2index[aspect])
          score = item_aspect_quality[item_id2index[item_id]][aspect2index[aspect]]
        except:
          print(sys.exc_info()[0])
          score = 0
        for opinion in opinions['opinions'].values():
          for sentence in opinion['sentences']:
            data.append((score, sentence))
    return data

  def export_text_completion(self, output_dir, filename='scored_sentences'):
    text_completion_data = self._transform_to_text_completion(self.review_ids)
    output_file_path = os.path.join(output_dir, filename)
    with open(output_file_path, 'w') as output_file:
      for (score, sentence) in text_completion_data:
        output_file.write(str(score) + ' ' + sentence + '\n')

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-d', '--data', type=str, default='data/raw/train.json.gz')
  parser.add_argument('-pos', '--pos_profile_file', type=str, default='data/sentires/profile/example.pos.profile')
  parser.add_argument('-neg', '--neg_profile_file', type=str, default='data/sentires/profile/example.neg.profile')
  parser.add_argument('-efm', '--efm_ouput_dir', type=str, default='data/efm_exported_result')
  parser.add_argument('-o', '--output_dir', type=str, default='dist/', help='Ouput directory')
  return parser.parse_args()

def main():
  args = parse_args()
  parser = SentiresProfileParser(args.data, args.pos_profile_file, args.neg_profile_file, args.efm_ouput_dir)
  # parser.export_arff(args.output_dir)
  # parser.export_context2vec(args.output_dir)
  parser.export_text_completion(args.output_dir)

if __name__ == '__main__':
  main()

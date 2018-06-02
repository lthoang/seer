import os
from tqdm import tqdm
class DataLoader():
  def __init__(self, exported_model_path='./data/exported_model'):
    self.user_feature_attention_path = os.path.join(exported_model_path, 'user_feature_attention')
    self.item_feature_quality_path = os.path.join(exported_model_path, 'item_feature_quality')
    self.feature_dict_path = os.path.join(exported_model_path, 'feature_dict')
    self.feature_dict = {}
    self.user_feature_attention = {}
    self.item_feature_quality = {}
    self._parse_model()
  
  def _parse_model(self):
    with open(self.feature_dict_path, 'r') as feature_dict_file:
      line = feature_dict_file.readline()
      line = line.strip()[1:-1] # remove open and close brackets '{a=1, b=2} ' => 'a=1, b=2'
      for pair in tqdm(line.split(',')):
        value_key = pair.split('=')
        self.feature_dict[int(value_key[1].strip())] = value_key[0].strip()
    with open(self.user_feature_attention_path, 'r') as user_feature_attention_file:
      line = user_feature_attention_file.readline()
      for line in tqdm(user_feature_attention_file):
        parsed = line.strip().split()
        user_id, feature_id, score = int(parsed[0]), int(parsed[1]), float(parsed[2])
        if user_id not in self.user_feature_attention.keys(): 
          self.user_feature_attention[user_id] = {}
        self.user_feature_attention[user_id][feature_id] = score
    with open(self.item_feature_quality_path, 'r') as item_feature_quality_file:
      line = item_feature_quality_file.readline()
      for line in tqdm(item_feature_quality_file):
        parsed = line.strip().split()
        item_id, feature_id, score = int(parsed[0]), int(parsed[1]), float(parsed[2])
        if item_id not in self.item_feature_quality.keys():
          self.item_feature_quality[item_id] = {}
        self.item_feature_quality[item_id][feature_id] = score
    

if __name__ == '__main__':
  data = DataLoader()
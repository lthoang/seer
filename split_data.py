import sys
import os
import json
from tqdm import tqdm

def split_data(path, output_dir, train_ratio=.8):
  total_train = int(sum(1 for line in open(path)) * train_ratio)
  with open(path) as data_file:
    count = 0
    for line in tqdm(data_file):
      json_data = json.loads(line)
      if count < total_train:
        train_filename = os.path.join(output_dir, os.path.basename(path) + '.train.json')
        with open(train_filename, 'a') as file:
          file.write(json.dumps(json_data) + '\n')
      else:
        test_filename = os.path.join(output_dir, os.path.basename(path) + '.test.json')
        with open(test_filename, 'a') as file:
          file.write(json.dumps(json_data) + '\n')
      count += 1


if len(sys.argv) < 4:
  sys.exit('Usage: %s data-dir output-dir train_ratio' % sys.argv[0])
output_path = sys.argv[2]
data_dir = sys.argv[1]
train_ratio = float(sys.argv[3])
files = os.listdir(data_dir)
for file in tqdm(files):
  if os.path.splitext(file)[1] == '.json':
    output_dir = output_path #os.path.join(output_path, os.path.splitext(file)[0])
    is_exist = os.path.exists(output_dir)
    if not is_exist:
      os.makedirs(output_dir)
    split_data(os.path.join(data_dir, file), output_dir, train_ratio)
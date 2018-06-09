import sys
import os
import json
from tqdm import tqdm

def split_data(path, output_dir, train_ratio=.8):
  total_train = int(sum(1 for line in open(path)) * train_ratio)
  train_filename = os.path.join(output_dir, os.path.basename(path) + '.train.json')
  test_filename = os.path.join(output_dir, os.path.basename(path) + '.test.json')
  with open(path) as data_file:
    count = 0
    for line in tqdm(data_file):
      json_data = json.loads(line)
      if count < total_train:
        with open(train_filename, 'a') as file:
          file.write(json.dumps(json_data) + '\n')
      else:
        with open(test_filename, 'a') as file:
          file.write(json.dumps(json_data) + '\n')
      count += 1

num_of_user = -1
if len(sys.argv) < 4:
  sys.exit('Usage: %s data_dir output_dir train_ratio [num_of_user=-1]' % sys.argv[0])
elif len(sys.argv) > 4:
  num_of_user = int(float(sys.argv[4]))

output_path = sys.argv[2]
data_dir = sys.argv[1]
train_ratio = float(sys.argv[3])
files = os.listdir(data_dir)
output_dir = output_path #os.path.join(output_path, os.path.splitext(file)[0])
is_exist = os.path.exists(output_dir)
if not is_exist:
  os.makedirs(output_dir)

f_count = 0
for f in tqdm(files):
  if os.path.splitext(f)[1] == '.json':
    if (f_count - num_of_user) == 0: break
    split_data(os.path.join(data_dir, f), output_dir, train_ratio)
    f_count += 1
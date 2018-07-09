import argparse
import os, re

def read_config_file(filename):
  params = {}
  config_path = filename[:filename.rfind('/') + 1]
  params['config_path'] = config_path
  with open(filename, 'r') as f:
    for line in f:
      if not line.startswith('#'):
        [param, value] = line.strip().split()
        params[param] = value
  return params

def purge(directory, pattern, white_list=[]):
  for f in os.listdir(directory):
    if re.search(pattern, f):
      if f not in white_list:
        os.remove(os.path.join(directory, f))

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-m', '--model', default='result/model.params', help='Model info filename')
  args = parser.parse_args()
  return args

def main():
  args = parse_arguments()
  params = read_config_file(args.model)
  purge(params['config_path'], re.compile(r"model_epoch"), [params['best_model_filename']])

if __name__ == '__main__':
  main()
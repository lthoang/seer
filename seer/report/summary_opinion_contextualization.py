import os
import argparse
import pandas as pd
from ..common.defs import RESULT_FILENAME

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indirs', default='result/path1,result/path2')
  parser.add_argument('-o', '--out', default='result')
  args = parser.parse_args()
  print('')
  return args

def summary_result(args):
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  headers = ['R@1', 'R@3', 'R@5', 'R@10', 'R@20', 'R@30', 'R@50', 'R@100', 'mrr']
  directories = args.indirs.split(',')

  report = pd.DataFrame(columns=headers)

  for directory in directories:
    result_path = os.path.join(directory, RESULT_FILENAME)
    if os.path.exists(result_path):
      df = pd.read_csv(result_path)
      for i, r in df.iterrows():
        df_temp = pd.DataFrame([r.tolist()], columns=headers)
        report = report.append(df_temp)
    else:
      print('WARN - File not found {}'.format(result_path))
      report = report.append(pd.DataFrame([[None] * (len(headers))], columns=headers))

  report.to_csv(os.path.join(args.out, 'report.csv'), index=False)


if __name__ == '__main__':
  summary_result(parse_arguments())
import os
import argparse
import pandas as pd
from defs import RESULT_FILENAME

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', default='result')
  parser.add_argument('-o', '--out', default='result')
  parser.add_argument('-s', '--subdir', default='')
  parser.add_argument('-c', '--contexts', default='c2v,sc2v,rsc2v,sc2vs,sec2v,sec2va')
  args = parser.parse_args()
  print('')
  return args

def main():
  args = parse_arguments()
  if not os.path.exists(args.out):
    os.makedirs(args.out)
  headers = ['context', 'mrr', 'recalls_1', 'recalls_3', 'recalls_5', 'recalls_10', 'recalls_20', 'recalls_30', 'recalls_50', 'recalls_100']
  contexts = args.contexts.split(',')
  directory = args.indir
  result_filename = RESULT_FILENAME

  report = pd.DataFrame(columns=headers)

  for context in contexts:
    result_path = os.path.join(directory, context, args.subdir, result_filename)
    df = pd.read_csv(result_path)
    for i, r in df.iterrows():
      df_temp = pd.DataFrame([[context] + r.tolist()], columns=headers)
      report = report.append(df_temp)

  report.to_csv(os.path.join(args.out, 'report.csv'), index=False)


if __name__ == '__main__':
  main()
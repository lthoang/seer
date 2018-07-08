import os
import argparse
import pandas as pd

headers = ['context', 'mrr', 'recalls_1', 'recalls_3', 'recalls_5', 'recalls_10', 'recalls_20', 'recalls_30', 'recalls_50', 'recalls_100']
contexts = ['c2v', 'sc2v', 'rsc2v', 'sc2vs', 'sec2v', 'sec2va']
directory = './result/items/strict/2258/'
result_filename = 'results.csv'

report = pd.DataFrame(columns=headers)

for context in contexts:
  df = pd.read_csv(os.path.join(directory, context, result_filename))
  for i, r in df.iterrows():
    df_temp = pd.DataFrame([[context] + r.tolist()], columns=headers)
    report = report.append(df_temp)

report.to_csv(os.path.join(directory, 'report.csv'), index=False)


def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', default='result')
  parser.add_argument('-o', '--out', default='result')
  args = parser.parse_args()
  print('')
  return args

def main():
  args = parse_arguments()
  headers = ['context', 'mrr', 'recalls_1', 'recalls_3', 'recalls_5', 'recalls_10', 'recalls_20', 'recalls_30', 'recalls_50', 'recalls_100']
  contexts = ['c2v', 'sc2v', 'rsc2v', 'sc2vs', 'sec2v', 'sec2va']
  directory = args.indir
  result_filename = 'results.csv'

  report = pd.DataFrame(columns=headers)

  for context in contexts:
    df = pd.read_csv(os.path.join(directory, context, result_filename))
    for i, r in df.iterrows():
      df_temp = pd.DataFrame([[context] + r.tolist()], columns=headers)
      report = report.append(df_temp)

  report.to_csv(os.path.join(args.out, 'report.csv'), index=False)


if __name__ == '__main__':
  main()
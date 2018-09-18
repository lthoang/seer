'''
Converts a single large corpus file into a directory, in which for every sentence length k there is a separate file containing all sentences of that length. 
'''
import os
import re
import sys
import argparse
import pandas as pd
from tqdm import tqdm
from collections import Counter
from defs import SENT_COUNTS_FILENAME, WORD_COUNTS_FILENAME, TOTAL_COUNTS_FILENAME, ASPECT_COUNTS_FILENAME, OPINION_COUNTS_FILENAME
from util import save_count

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/train.csv', help='Training file name')
  parser.add_argument('-l', '--max_length', default=128, help='Max sentence length')
  args = parser.parse_args()
  return args

def main(args):
  corpus_file_path = args.input
  max_sent_len = args.max_length
  print('Using max sentence length: ', max_sent_len)
  corpus_dir = corpus_file_path[:corpus_file_path.rfind('/') + 1]
  df = pd.read_csv(corpus_file_path)

  df = df[df['sentence_len'] <= max_sent_len]

  sentence_lens = set(df['sentence_len'])
  for l in tqdm(sentence_lens):
    df_l = df[df['sentence_len'] == l]
    df_l.to_csv(os.path.join(corpus_dir, 'sent.{}'.format(l)), index=False)

  save_count(list(df['sentence_len'].apply(lambda x: 'sent.{}'.format(x))), os.path.join(corpus_dir, SENT_COUNTS_FILENAME))
  all_words = sum(list(df['sentence'].apply(lambda x: x.split())), [])
  save_count(all_words, os.path.join(corpus_dir, WORD_COUNTS_FILENAME))
  save_count(list(df['aspect']), os.path.join(corpus_dir, ASPECT_COUNTS_FILENAME))
  save_count(list(df['opinion']), os.path.join(corpus_dir, OPINION_COUNTS_FILENAME))

  with open(os.path.join(corpus_dir, TOTAL_COUNTS_FILENAME), 'w') as totals_file:
    totals_file.write('total sentences read: {}\n'.format(len(df)))
    totals_file.write('total words read: {}\n'.format(len(all_words)))

  print('Done')

if __name__ == '__main__':
  main(parse_arguments())
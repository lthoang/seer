'''
Converts a single large corpus file into a directory, in which for every sentence length k there is a separate file containing all sentences of that length. 
'''
import argparse
import sys
import os
import re
import csv
from tqdm import tqdm
from collections import Counter
from defs import SENT_COUNTS_FILENAME, WORD_COUNTS_FILENAME, TOTAL_COUNTS_FILENAME, DATA_FIELD_NAMES
from util import save_count

def get_file(sub_files, corpus_dir, num_file_name):
  if num_file_name not in sub_files:
    full_file_name = os.path.join(corpus_dir, num_file_name)
    sub_files[num_file_name] = open(full_file_name, 'w')
    writer = csv.DictWriter(sub_files[num_file_name], fieldnames=DATA_FIELD_NAMES)
    writer.writeheader()
  return csv.DictWriter(sub_files[num_file_name], fieldnames=DATA_FIELD_NAMES)

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/text_completion/train.csv', help='Training file name')
  parser.add_argument('-l', '--max_length', default=128, help='Max sentence length')
  args = parser.parse_args()
  return args

def main():
  args = parse_arguments()
  corpus_file_path = args.input
  max_sent_len = args.max_length
  print('Using max sentence length: ', max_sent_len)
  corpus_dir = corpus_file_path[:corpus_file_path.rfind('/') + 1]

  sub_files = {}
  sent_counts = Counter()
  word_counts = Counter()

  with open(corpus_file_path, 'r') as f:
    reader = csv.DictReader(f)
    header = reader.fieldnames
    for row in tqdm(reader, desc=corpus_file_path):
      words = row['sentence'].strip().lower().split()
      wordnum = len(words)
      if wordnum > 1 and wordnum <= max_sent_len:
        num_filename = 'sent.{}'.format(wordnum)
        sub_file = get_file(sub_files, corpus_dir, num_filename)
        sub_file.writerow(row)
        sent_counts[num_filename] += 1
        for word in words:
          word_counts[word] += 1

  for sub_file in sub_files.values():
    sub_file.close()

  save_count(sent_counts, os.path.join(corpus_dir, SENT_COUNTS_FILENAME))
  save_count(word_counts, os.path.join(corpus_dir, WORD_COUNTS_FILENAME))
  with open(os.path.join(corpus_dir, TOTAL_COUNTS_FILENAME), 'w') as totals_file:
    totals_file.write('total sentences read: {}'.format(sum(sent_counts.values())))
    totals_file.write('total words read: {}\n'.format(sum(word_counts.values())))

  print('Done')

if __name__ == '__main__':
  main()
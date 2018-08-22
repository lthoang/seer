import os
import argparse
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp
from defs import SPLITTED_TRAIN_FILE, SPLITTED_TEST_FILE, SPLITTED_VALIDATION_FILE, REVIEW_DIR, REVIEW_TRAIN_FILE, REVIEW_VALIDATION_FILE, REVIEW_TEST_FILE

def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--indir', type=str, default='data', help='')
  parser.add_argument('-r', '--raw_review_file', type=str, default='data/raw/reviews.json.gz')
  parser.add_argument('-o', '--out', type=str, default='dist', help='Ouput path')
  return parser.parse_args()

def export_review(raw_df, splitted_file, output_file):
  splitted_df = pd.read_csv(splitted_file)
  raw_df['id'] = raw_df['reviewerID'].map(str) + '-' + raw_df['asin'].map(str)
  splitted_df['id'] = splitted_df['reviewerID'].map(str) + '-' + splitted_df['asin'].map(str)
  out_df = raw_df[(raw_df['id'].isin(list(splitted_df['id'])))]
  out_df.drop(columns=['id']).to_csv(output_file, index=False)

def main(args):
  review_path = os.path.join(args.out, REVIEW_DIR)
  if not os.path.exists(review_path):
    os.makedirs(review_path)

  raw_df = pd.read_json(args.raw_review_file, lines=True)
  mp.Process(target=export_review, args=(raw_df, os.path.join(args.indir, SPLITTED_TRAIN_FILE), os.path.join(args.out, REVIEW_TRAIN_FILE))).start()
  mp.Process(target=export_review, args=(raw_df, os.path.join(args.indir, SPLITTED_VALIDATION_FILE), os.path.join(args.out, REVIEW_VALIDATION_FILE))).start()
  mp.Process(target=export_review, args=(raw_df, os.path.join(args.indir, SPLITTED_TEST_FILE), os.path.join(args.out, REVIEW_TEST_FILE))).start()

if __name__ == '__main__':
  main(parse_args())

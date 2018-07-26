import os
import sys
import json
import argparse
import pandas as pd
from tqdm import tqdm
from defs import SPLITTED_DIR, SENTIRES_DIR, GROUPED_DIR, FILTERED_FILE, SPLITTED_TRAIN_FILE, SPLITTED_VALIDATION_FILE, SPLITTED_TEST_FILE

def parse_arguments():
  parser = argparse.ArgumentParser()
  parser.add_argument('-i', '--input', default='data/raw/merged.json.gz', help='Input file')
  parser.add_argument('-o', '--out', default='dist', help='Ouput directory')
  parser.add_argument('-n', '--number_of_items', type=int, default=-1, help='Number of items to split data')
  parser.add_argument('-p', '--filename_prefix', type=str, default='data', help='Output sentires file prefix')
  parser.add_argument('-rt', '--ratio_train', type=float, default=.8, help='Training set ratio')
  parser.add_argument('-rv', '--ratio_validation', type=float, default=.1, help='Validation set ratio')
  parser.add_argument('-mr', '--min_reviews', type=int, default=0, help='Minimum number of reviews')
  args = parser.parse_args()
  print('Input raw file:', args.input)
  assert(args.ratio_train > 0 and args.ratio_validation > 0 and 1. - args.ratio_train - args.ratio_validation > 0)
  print('Train/validation:', args.ratio_train, args.ratio_validation)
  print('')
  return args

def export_reviews_grouped_by_items(output_dir, reviews):
  item_reviews_files = []
  grouped_path = os.path.join(output_dir, GROUPED_DIR)
  if not os.path.exists(grouped_path):
    os.makedirs(grouped_path)
  item_ids = set(list(reviews['asin']))
  for item_id in tqdm(item_ids, desc='Exporting reviews group by items'):
    review_file = os.path.join(grouped_path, item_id)
    item_reviews_files.append((item_id, review_file))
    reviews[reviews['asin'] == item_id].sort_values(by=['unixReviewTime']).to_csv(review_file, index=False)
  return item_reviews_files

def export_splitted_file(args, output_dir, item_reviews_files):
  splitted_path = os.path.join(output_dir, SPLITTED_DIR)
  if not os.path.exists(splitted_path):
    os.makedirs(splitted_path)
  train_dfs = []
  val_dfs = []
  test_dfs = []
  for _, review_file in tqdm(item_reviews_files, desc='Splitting data'):
    item_reviews = pd.read_csv(review_file)
    df_count = int(len(item_reviews))
    num_train = int(df_count * args.ratio_train)
    num_validation = int(df_count * args.ratio_validation)
    train_dfs.append(item_reviews[:num_train])
    val_dfs.append(item_reviews[num_train:(num_train + num_validation)])
    test_dfs.append(item_reviews[(num_train + num_validation):])
  train = pd.concat(train_dfs)
  val = pd.concat(val_dfs)
  test = pd.concat(test_dfs)
  print('Exporting data to files')
  train.to_csv(os.path.join(output_dir, SPLITTED_TRAIN_FILE), index=False)
  val.to_csv(os.path.join(output_dir, SPLITTED_VALIDATION_FILE), index=False)
  test.to_csv(os.path.join(output_dir, SPLITTED_TEST_FILE), index=False)
  print('Done exporting data to files')

def export_sentires_data(args, output_dir, item_reviews_files):
  sentires_path = os.path.join(output_dir, SENTIRES_DIR)
  if not os.path.exists(sentires_path):
    os.makedirs(sentires_path)
  raw_file = open(os.path.join(sentires_path, '{}.raw'.format(args.filename_prefix)), 'w')
  product_file = open(os.path.join(sentires_path, '{}.product'.format(args.filename_prefix)), 'w')
  product_file_review_level = open(os.path.join(sentires_path, '{}.review.product'.format(args.filename_prefix)), 'w')
  for item_id, reviews_file in item_reviews_files:
    item_reviews = pd.read_csv(reviews_file)
    product_file.write("{}\t{}\t{}\n".format(item_id, len(item_reviews), "http://dummy.url"))
    for i, r in item_reviews.iterrows():
      product_file_review_level.write("{}\t{}\t{}\n".format("-".join([str(r['reviewerID']), str(r['asin']), str(r['overall'])]), 1, "http://dummy.url"))
      product_file_review_level.write("\t<DOC>\n\t{}\n\t{}\n\t</DOC>\n".format(r['summary'], r['reviewText']))
      product_file.write("\t<DOC>\n\t{}\n\t{}\n\t</DOC>\n".format(r['summary'], r['reviewText']))
      raw_file.write("<DOC>\n{}\n{}\n</DOC>\n".format(r['summary'], r['reviewText']))
    print('ITEM_ID: {} - {} reviews are processed'.format(item_id, len(item_reviews)))
  raw_file.close()
  product_file.close()
  product_file_review_level.close()

def main():
  args = parse_arguments()
  output_dir = args.out

  if not os.path.exists(output_dir):
    os.makedirs(output_dir)

  print('Reading data from input...')
  raw = pd.read_json(args.input, lines=True)
  print('Done reading data from input...')
  print('Counting number of reviews in every item')
  reviews_by_item_count = raw.groupby(['asin']).size().reset_index(name='count')
  print('Done counting number of reviews in every item')
  print('Filtering out items with number of reviews less than', args.min_reviews)
  filtered_out_items = list(reviews_by_item_count[reviews_by_item_count['count'] < args.min_reviews]['asin'])
  filtered_reviews = raw[(~raw['asin'].isin(filtered_out_items))].sort_values(by=['asin'])
  print('Done filtering out items with number of reviews less than', args.min_reviews)
  print('Saving filtered data to', os.path.join(output_dir, FILTERED_FILE))
  filtered_reviews.to_csv(os.path.join(output_dir, FILTERED_FILE), index=False)
  print('Done saving filtered data to', os.path.join(output_dir, FILTERED_FILE))
  print('Exporting reviews group by items')
  item_reviews_files = export_reviews_grouped_by_items(output_dir, filtered_reviews)
  print('Done exporting reviews group by items')
  number_of_items = args.number_of_items if args.number_of_items > 0 else len(item_reviews_files)
  print('Exporting splitted data')
  export_splitted_file(args, output_dir, item_reviews_files[:number_of_items])
  print('Done exporting splitted data')
  print('Exporting sentires data')
  export_sentires_data(args, output_dir, item_reviews_files[:number_of_items])
  print('Done exporting sentires data')
  print('Done')

if __name__ == '__main__':
  main()
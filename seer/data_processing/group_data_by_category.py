import os
import argparse
import pandas as pd
from tqdm import tqdm
import ast
import json
from ..utils.util import *
from ..common.defs import *

VALID_CHARS_FILENAME = '-_.() abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
SUMMARY_FILENAME = 'summary.csv'
CATEGORY_ITEM_FILENAME = 'item_by_category.json'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--meta_file', type=str,
                        default='data/meta_Electronics.json.gz')
    parser.add_argument('-r', '--review_file', type=str,
                        default='data/reviews_Electronics_5.json.gz')
    parser.add_argument('-o', '--out', type=str,
                        default='dist', help='Ouput path')
    return parser.parse_args()


def to_gz_file_name(category):
    return ''.join(c for c in category if c in VALID_CHARS_FILENAME) + '.json.gz'


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)
    meta_file = args.meta_file
    review_file = args.review_file
    item_by_category = {}
    readline_f = readline_gzip if os.path.splitext(
        meta_file)[1] == '.gz' else readline
    for line in tqdm(readline_f(meta_file), desc=meta_file):
        json_content = ast.literal_eval(line)
        for category in json_content['categories'][0]:
            if category not in item_by_category:
                item_by_category[category] = [json_content['asin']]
            else:
                item_by_category[category] += [json_content['asin']]

    with open(os.path.join(args.out, CATEGORY_ITEM_FILENAME), 'w') as f:
        json.dump(item_by_category, f)

    df = pd.read_json(review_file, lines=True)
    summary_count = []
    for category, items in item_by_category.items():
        category_df = df[df['asin'].isin(items)]
        category_df.to_json(os.path.join(args.out, to_gz_file_name(
            category)), orient='records', lines=True, compression='gzip')
        summary_count.append({'category': category, 'item_count': len(
            set(category_df['asin'])), 'review_count': len(category_df)})
    pd.DataFrame(data=summary_count, columns=['category', 'item_count', 'review_count']).sort_values(
        ['item_count'], ascending=False).to_csv(os.path.join(args.out, SUMMARY_FILENAME), index=False)


if __name__ == '__main__':
    main(parse_args())

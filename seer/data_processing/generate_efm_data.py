import os
import re
import argparse
import pandas as pd
from tqdm import tqdm
from ..utils.util import *
from ..common.defs import *


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str, default='data/')
    parser.add_argument('-o', '--out', type=str, default='dist/',
                        help='Ouput directory')
    return parser.parse_args()


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    input_dir = args.indir
    train = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
    test = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))
    train[['reviewerID', 'asin', 'overall', 'unixReviewTime']].to_csv(os.path.join(args.out, 'train.txt'), header=False, index=False)
    test[['reviewerID', 'asin', 'overall', 'unixReviewTime']].to_csv(os.path.join(args.out, 'test.txt'), header=False, index=False)
    profile = pd.read_csv(os.path.join(input_dir, 'profile.csv'))
    profile['aspect_sentiment'] = profile['aspect'].map(str) + ':' + profile['opinion'].map(str) + ':' + profile['sentiment'].map(str)
    sentiment = profile.groupby(['reviewerID', 'asin'])['aspect_sentiment'].apply(list).reset_index()
    sentiment['aspect_sentiment'] = sentiment['aspect_sentiment'].apply(lambda x: ','.join(x))
    sentiment[['reviewerID', 'asin', 'aspect_sentiment']].to_csv(os.path.join(args.out, 'sentiment.txt'), header=False, index=False)

    print('Done')


if __name__ == '__main__':
    main(parse_args())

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
    parser.add_argument('-o', '--out', type=str,
                        default='dist/', help='Ouput directory')
    return parser.parse_args()


def export_uif(profile, user2index, item2index, aspect2index, path):
    uif = profile
    if len(profile) > 0:
        uif['total_sentiment'] = uif['sentiment'] * uif['sentence_count']
        uif = uif.groupby(['reviewerID', 'asin', 'overall', 'aspect'])[
            'total_sentiment'].sum().reset_index()
        uif['aspect_id'] = uif['aspect'].map(aspect2index)
        uif['aspect_sentiment'] = uif['aspect_id'].map(
            str) + ':' + uif['total_sentiment'].map(str)
        uif = uif.groupby(['reviewerID', 'asin', 'overall'])[
            'aspect_sentiment'].apply(list).reset_index()
        uif['aspect_sentiment'] = uif['aspect_sentiment'].apply(
            lambda x: ' '.join(x))
        uif['user_id'] = uif['reviewerID'].map(user2index)
        uif['item_id'] = uif['asin'].map(item2index)
        uif[['user_id', 'item_id', 'overall', 'aspect_sentiment']].to_csv(
            path, header=False, index=False)
    else:
        empty_file(path)


def export_positive_uifo(profile, user2index, item2index, aspect2index, opinion2index, path):
    '''
    MTER only include positive phrases for explanation
    '''
    profile = profile[profile['sentiment'] >
                      0]  # only include positive phrases
    export_uifo(profile, user2index, item2index,
                aspect2index, opinion2index, path)


def export_uifo(profile, user2index, item2index, aspect2index, opinion2index, path):
    uifo = profile
    if len(profile) > 0:
        uifo = uifo.groupby(['reviewerID', 'asin', 'aspect', 'opinion'])[
            'sentence_count'].sum().reset_index()
        uifo['user_id'] = uifo['reviewerID'].map(user2index)
        uifo['item_id'] = uifo['asin'].map(item2index)
        uifo['aspect_id'] = uifo['aspect'].map(aspect2index)
        uifo['opinion_id'] = uifo['opinion'].map(opinion2index)
        uifo[['user_id', 'item_id', 'aspect_id', 'opinion_id',
              'sentence_count']].to_csv(path, header=False, index=False)
    else:
        empty_file(path)


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    input_dir = args.indir
    train = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
    test = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))

    item2index = load_dict(os.path.join(args.out, ITEM_DICT_FILENAME))
    user2index = load_dict(os.path.join(args.out, USER_DICT_FILENAME))
    aspect2index = load_dict(os.path.join(args.out, ASPECT_DICT_FILENAME))
    opinion2index = load_dict(os.path.join(args.out, OPINION_DICT_FILENAME))

    export_uif(train, user2index, item2index, aspect2index,
               os.path.join(args.out, UIF_TRAIN_FILENAME))
    export_uif(test, user2index, item2index, aspect2index,
               os.path.join(args.out, UIF_TEST_FILENAME))
    export_positive_uifo(train, user2index, item2index, aspect2index,
                         opinion2index, os.path.join(args.out, UIFO_TRAIN_FILENAME))
    export_positive_uifo(test, user2index, item2index, aspect2index,
                         opinion2index, os.path.join(args.out, UIFO_TEST_FILENAME))
    print('Done')


if __name__ == '__main__':
    main(parse_args())

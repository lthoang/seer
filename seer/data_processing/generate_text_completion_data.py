import os
import sys
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp
from tqdm import tqdm
from ..utils.util import *
from ..common.defs import *
from ..base_model.efm import EFMReader
from ..base_model.mter import MTERReader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str, default='data')
    parser.add_argument('-o', '--out', type=str,
                        default='dist/', help='Ouput directory')
    parser.add_argument('-efm', '--efm_dir', type=str,
                        default='data/efm_result')
    parser.add_argument('-mter', '--mter_dir', type=str,
                        default='data/mter_result')
    return parser.parse_args()


def export_text_completion_data(profile, efm, mter, path):
    df = profile
    df['uif'] = df[['reviewerID', 'asin', 'aspect']].apply(tuple, axis=1)
    df['aspect_score_efm'] = df.apply(lambda row: efm.get_aspect_score(row['reviewerID'], row['asin'], row['aspect']), axis=1)
    df['aspect_score_mter'] = df['uif'].map(mter.get_aspect_score)
    df = df.drop(columns=['uif'])
    df.to_csv(path, index=False)
    print('Done export data to', path)


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    input_dir = args.indir
    train = pd.read_csv(os.path.join(input_dir, SPLITTED_TRAIN_FILE))
    validation = pd.read_csv(os.path.join(input_dir, SPLITTED_VALIDATION_FILE))
    # keep only opinions appear in training data
    validation = validation[validation['opinion'].isin(list(train['opinion']))]
    test = pd.read_csv(os.path.join(input_dir, SPLITTED_TEST_FILE))
    # keep only opinions appear in training data
    test = test[test['opinion'].isin(list(train['opinion']))]

    efm = EFMReader(args.efm_dir)
    mter = MTERReader(args.indir, args.mter_dir)
    mp.Process(target=export_text_completion_data, args=(
        train, efm, mter, os.path.join(args.out, TRAIN_FILENAME))).start()
    mp.Process(target=export_text_completion_data, args=(
        validation, efm, mter, os.path.join(args.out, VALIDATION_FILENAME))).start()
    mp.Process(target=export_text_completion_data, args=(
        test, efm, mter, os.path.join(args.out, TEST_FILENAME))).start()


if __name__ == '__main__':
    main(parse_args())

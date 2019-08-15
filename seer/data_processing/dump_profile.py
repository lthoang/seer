import os
import re
import csv
import argparse
import pandas as pd
from tqdm import tqdm
from ..utils.util import readline, readline_gzip, parse_sentence
from collections import Counter

POS_PROFILE_DUMP_FILENAME = 'profile.pos.dump.csv'
NEG_PROFILE_DUMP_FILENAME = 'profile.neg.dump.csv'
PROFILE_DUMP_FILENAME = 'profile.dump.csv'


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--out', type=str,
                        default='dist/', help='Ouput directory')
    parser.add_argument('-pos', '--pos_profile_file', type=str,
                        default='data/sentires/profile/example.pos.profile')
    parser.add_argument('-neg', '--neg_profile_file', type=str,
                        default='data/sentires/profile/example.neg.profile')
    return parser.parse_args()


def export_profile_csv(path, output, sentiment=1):
    columns = ['reviewerID', 'asin', 'overall', 'unixReviewTime', 'aspect_pos', 'aspect',
               'opinion_pos', 'opinion', 'sentence', 'sentence_len', 'sentence_count', 'sentiment']
    df = pd.DataFrame(columns=columns)
    record = {'sentiment': sentiment}
    cur_product = None
    cur_aspect = None
    cur_opinion = None
    readline_f = readline_gzip if os.path.splitext(
        path)[1] == '.gz' else readline
    with open(output, 'w') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for line in tqdm(readline_f(path), desc=path):
            tokens = line.split('\t')
            if tokens[0] == 'e':
                cur_product = tokens[2].strip()
                user_id, item_id, rating, unixReviewTime = parse_review_id(
                    cur_product)
                record.update({'reviewerID': user_id, 'asin': item_id,
                               'overall': rating, 'unixReviewTime': unixReviewTime})
            elif tokens[0] == 'f':
                cur_aspect = tokens[2].strip()
            elif tokens[0] == 'o':
                cur_opinion = tokens[3].strip()
            elif tokens[0] == 'c':
                sentence = tokens[4].strip()
                match = re.search(r"\((\d+)\)$", sentence)
                sentence_count = int(float(match.group(1))) if match else 1
                sentence = re.sub(r"\(\d+\)$", "", sentence).strip().lower()
                sentence, sentence_len, opinion_pos, opinion, aspect_pos, aspect = parse_sentence(
                    sentence, cur_opinion, cur_aspect)
                record.update({'sentence': sentence, 'sentence_len': sentence_len, 'sentence_count': sentence_count,
                               'opinion_pos': opinion_pos, 'opinion': opinion, 'aspect_pos': aspect_pos, 'aspect': aspect})
                writer.writerow(record)


def parse_review_id(review_id):
    tokens = review_id.split('-')
    user_id, item_id, overall_rating, unixReviewTime = tokens[0], tokens[1], tokens[2], tokens[3]
    return user_id, item_id, overall_rating, unixReviewTime


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    pos_profile_dump_file = os.path.join(args.out, POS_PROFILE_DUMP_FILENAME)
    neg_profile_dump_file = os.path.join(args.out, NEG_PROFILE_DUMP_FILENAME)
    export_profile_csv(args.pos_profile_file, pos_profile_dump_file, 1)
    export_profile_csv(args.neg_profile_file, neg_profile_dump_file, -1)
    pos_profile = pd.read_csv(pos_profile_dump_file)
    neg_profile = pd.read_csv(neg_profile_dump_file)
    profile = pd.concat([pos_profile, neg_profile])
    profile.to_csv(os.path.join(args.out, PROFILE_DUMP_FILENAME), index=False)


if __name__ == '__main__':
    main(parse_args())

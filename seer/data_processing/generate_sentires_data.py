import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm
from ..common.defs import SENTIRES_DIR


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-i', '--input', default='data/raw/merged.json.gz', help='Input file')
    parser.add_argument('-o', '--out', default='dist', help='Ouput directory')
    parser.add_argument('-p', '--filename_prefix', type=str,
                        default='data', help='Output sentires file prefix')
    args = parser.parse_args()
    print('Input raw file:', args.input)
    print('')
    return args


def export_sentires_data(args, output_dir, reviews):
    sentires_path = os.path.join(output_dir, SENTIRES_DIR)
    if not os.path.exists(sentires_path):
        os.makedirs(sentires_path)
    raw_file = open(os.path.join(
        sentires_path, '{}.raw'.format(args.filename_prefix)), 'w')
    product_file_review_level = open(os.path.join(
        sentires_path, '{}.review.product'.format(args.filename_prefix)), 'w')
    for i, r in tqdm(reviews.iterrows(), desc='Exporting sentires data'):
        product_file_review_level.write("{}\t{}\t{}\n".format("-".join([str(r['reviewerID']), str(
            r['asin']), str(r['overall']), str(r['unixReviewTime'])]), 1, "http://dummy.url"))
        product_file_review_level.write(
            "\t<DOC>\n\t{}\n\t{}\n\t</DOC>\n".format(r['summary'], r['reviewText']))
        raw_file.write(
            "<DOC>\n{}\n{}\n</DOC>\n".format(r['summary'], r['reviewText']))
    raw_file.close()
    product_file_review_level.close()
    print('Done exporting sentires data')


def main():
    args = parse_arguments()
    output_dir = args.out

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    reviews = pd.read_json(args.input, lines=True)
    export_sentires_data(args, output_dir, reviews)


if __name__ == '__main__':
    main()

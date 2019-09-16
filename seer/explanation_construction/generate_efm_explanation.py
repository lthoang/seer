import argparse
from seer.base_model.efm import EFMReader
from .explanation_generation import get_target_explanations
from ..utils import array2string
from tqdm import tqdm
import pandas as pd


EFM_EXPLANATION_TEMPLATE = 'You might be interested in %s , on which this product performs %s'


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--target', type=str, default='dist/explanation.csv',
                        help='target file path')
    parser.add_argument('-efm', '--efm_dir', type=str, default='data/efm_result', help='Output EFM result directory')
    parser.add_argument('-o', '--out', type=str, default='dist/efm.csv', help='Output file path')
    return parser.parse_args()


def get_efm_explanation(aspect, score):
    if score >= 3.0:
        return EFM_EXPLANATION_TEMPLATE % (aspect, 'well')
    else:
        return EFM_EXPLANATION_TEMPLATE % (aspect, 'poorly')


def generate_efm_explanation(args):
    print('Read data')
    target = pd.read_csv(args.target)
    print('Filter null data')
    target = target[target['demand'].notnull()]
    tqdm.pandas(desc='Getting aspect from demand')
    target['aspects'] = target['demand'].progress_apply(lambda x: [demand.split('=')[0] for demand in x.split(',')])
    efm = EFMReader(args.efm_dir)
    tqdm.pandas(desc='Getting item aspect quality scores')
    target['quality scores'] = target.progress_apply(
        lambda row:
            [efm.get_aspect_quality(row['asin'], aspect) for aspect in row['aspects']],
        axis=1)
    tqdm.pandas(desc='Generating explanation')
    target['sentences'] = target.progress_apply(
        lambda row: ' . '.join([get_efm_explanation(aspect, score) for aspect, score in zip(row['aspects'], row['quality scores'])]),
        axis=1)
    target['aspects'] = target['aspects'].apply(lambda x: array2string(x))
    target[['reviewerID', 'asin', 'id', 'sentences', 'aspects', 'demand']].to_csv(args.out, index=False)


if __name__ == '__main__':
    generate_efm_explanation(parse_arguments())

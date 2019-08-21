from ..common.defs import *
from ..utils import *
from tqdm import tqdm
from collections import Counter
import os
import re
import sys
import argparse
import pandas as pd


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', default='data',
                        help='Corpus directory where training data file is')
    parser.add_argument('-l', '--max_length', default=128,
                        help='Max sentence length')
    parser.add_argument('-t', '--trimfreq', default=0, type=int,
                        help='minimum frequency for word in training')
    args = parser.parse_args()
    return args


def corpus_by_sent_length(corpus_dir, train_file, max_sent_len=128):
    df = pd.read_csv(train_file)
    df = df[df['sentence_len'] <= max_sent_len]

    sentence_lens = set(df['sentence_len'])
    for l in tqdm(sentence_lens):
        df_l = df[df['sentence_len'] == l]
        df_l.to_csv(os.path.join(corpus_dir, 'sent.{}'.format(l)), index=False)

    save_count(list(df['sentence_len'].apply(lambda x: 'sent.{}'.format(
        x))), os.path.join(corpus_dir, SENT_COUNTS_FILENAME))
    all_words = ' '.join(df['sentence'].tolist()).split()
    save_count(all_words, os.path.join(corpus_dir, WORD_COUNTS_FILENAME))
    save_count(list(df['aspect']), os.path.join(
        corpus_dir, ASPECT_COUNTS_FILENAME))
    save_count(list(df['opinion']), os.path.join(
        corpus_dir, OPINION_COUNTS_FILENAME))

    with open(os.path.join(corpus_dir, TOTAL_COUNTS_FILENAME), 'w') as totals_file:
        totals_file.write('total sentences read: {}\n'.format(len(df)))
        totals_file.write('total words read: {}\n'.format(len(all_words)))


def read_and_trim_vocab(corpus_dir, trimfreq):
    word2count = load_count(os.path.join(corpus_dir, WORD_COUNTS_FILENAME))
    aspect2count = load_count(os.path.join(corpus_dir, ASPECT_COUNTS_FILENAME))
    opinion2count = load_count(os.path.join(
        corpus_dir, OPINION_COUNTS_FILENAME))
    word2index = {'<UNK>': Toks.UNK, '<BOS>': Toks.BOS, '<EOS>': Toks.EOS}
    trimmed_word2count = Counter()
    trimmed_word2count[word2index['<UNK>']] = 0
    trimmed_word2count[word2index['<BOS>']] = 0
    trimmed_word2count[word2index['<EOS>']] = 0
    for word, count in word2count.items():
        if count >= trimfreq and word.lower() != '<unk>' and word.lower() != '<rw>':
            ind = len(word2index)
            word2index[word] = ind
            trimmed_word2count[ind] = count
        else:
            trimmed_word2count[word2index['<UNK>']] += count
    trimmed_aspects = [
        aspect for aspect in aspect2count if aspect in word2index]
    trimmed_opinions = [
        opinion for opinion in opinion2count if opinion in word2index]
    aspect2index = to_dict(['<UNK>'] + trimmed_aspects)
    opinion2index = to_dict(['<UNK>'] + trimmed_opinions)

    return trimmed_word2count, word2index, aspect2index, opinion2index


def get_aspect_opinions(path):
    aspect_opinions = {}
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, desc='Getting aspect-opinion pairs at {}'.format(path)):
            aspect, opinion = row['aspect'], row['opinion']
            if aspect not in aspect_opinions:
                aspect_opinions[aspect] = []
            if opinion not in aspect_opinions[aspect]:
                aspect_opinions[aspect].append(opinion)
    return aspect_opinions


def prepare_data(args):
    indir = args.indir
    train_file = os.path.join(indir, TRAIN_FILENAME)
    max_sent_len = args.max_length
    trimfreq = args.trimfreq
    print('Group sentences by length and export')
    corpus_by_sent_length(indir, train_file, max_sent_len)
    print('Done')


if __name__ == '__main__':
    prepare_data(parse_arguments())

import os
import csv
import numpy as np
from tqdm import tqdm
from chainer import cuda
import collections
from util import readline_gzip, readline, load_count
from defs import Toks, WORD_COUNTS_FILENAME, TRAIN_FILENAME, TEST_FILENAME

class DataLoader():
  def __init__(self, path, trimfreq=0, gpu=-1):
    self.path = path
    self.trimfreq = trimfreq
    self.trimmed_word2count, self.word2index, self.index2word = self.read_and_trim_vocab(path, trimfreq)
    self.gpu = gpu
    self.train_file = os.path.join(self.path, TRAIN_FILENAME)
    self.test_file = os.path.join(self.path, TEST_FILENAME)

  def read_and_trim_vocab(self, path, trimfreq):
    word2count = load_count(os.path.join(path, WORD_COUNTS_FILENAME))
    trimmed_word2count = collections.Counter()
    index2word = {Toks.UNK: '<UNK>', Toks.BOS: '<BOS>', Toks.EOS: '<EOS>'}
    word2index = {'<UNK>': Toks.UNK, '<BOS>': Toks.BOS, '<EOS>': Toks.EOS}
    unknown_counts = 0
    for word, count in word2count.items():
      if count >= trimfreq and word.lower() != '<unk>' and word.lower() != '<rw>':
        ind = len(word2index)
        word2index[word] = ind
        index2word[ind] = word
        trimmed_word2count[ind] = count
      else:
        unknown_counts += count
    trimmed_word2count[word2index['<BOS>']] = 0
    trimmed_word2count[word2index['<EOS>']] = 0
    trimmed_word2count[word2index['<UNK>']] = unknown_counts
    return trimmed_word2count, word2index, index2word

  def get_context2vec(self, path):
    sentences_by_len = {}
    with open(path, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, ascii=True, desc=path):
        if row['sentence_len'] not in sentences_by_len.keys():
          sentences_by_len[row['sentence_len']] = []
        sent_words = row['sentence'].split()
        assert(len(sent_words) > 1)
        sent_inds = []
        for word in sent_words:
          if word in self.word2index:
            ind = self.word2index[word]
          else:
            ind = self.word2index['<UNK>']
          sent_inds.append(ind)
        sentences_by_len[row['sentence_len']].append(sent_inds)
    return sentences_by_len

  def get_train_context2vec(self):
    return self.get_context2vec(self.train_file)

  def get_test_context2vec(self):
    return self.get_context2vec(self.test_file)

  def get_sentiment_context2vec(self, path):
    sentiment_sentences_by_len = {}
    with open(path, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, ascii=True, desc=path):
        if row['sentence_len'] not in sentiment_sentences_by_len.keys():
          sentiment_sentences_by_len[row['sentence_len']] = {'sentences': [], 'scores': []}
        sent_words = row['sentence'].split()
        assert(len(sent_words) > 1)
        sent_inds = []
        for word in sent_words:
          if word in self.word2index:
            ind = self.word2index[word]
          else:
            ind = self.word2index['<UNK>']
          sent_inds.append(ind)
        sentiment_sentences_by_len[row['sentence_len']]['sentences'].append(sent_inds)
        score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
        sentiment_sentences_by_len[row['sentence_len']]['scores'].append([score])
    return sentiment_sentences_by_len

  def get_train_sentiment_context2vec(self):
    return self.get_sentiment_context2vec(self.train_file)

  def get_test_sentiment_context2vec(self):
    return self.get_sentiment_context2vec(self.test_file)

  def get_opinion_completion_data(self, path):
    opinion_sentences = []
    with open(path, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, ascii=True, desc=path):
        opinion_sentences.append((row['opinion_pos'], row['opinion'], row['sentence']))
    return opinion_sentences

  def get_test_opinion_completion(self):
    return self.get_opinion_completion_data(self.test_file)

if __name__ == '__main__':
  import sys
  loader = DataLoader(sys.argv[1], int(sys.argv[2]))
  print(loader.get_train_context2vec())
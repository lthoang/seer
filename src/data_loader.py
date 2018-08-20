import os
import csv
import numpy as np
import math
from tqdm import tqdm
from chainer import cuda
import collections
from util import readline_gzip, readline, load_count, unique, to_dict, to_one_hot
from defs import Toks, WORD_COUNTS_FILENAME, ASPECT_COUNTS_FILENAME, OPINION_COUNTS_FILENAME, TRAIN_FILENAME, VALIDATION_FILENAME, TEST_FILENAME, SENT_COUNTS_FILENAME

class DataLoader():
  sent_counts_filename = SENT_COUNTS_FILENAME
  def __init__(self, args, rating_as_sentiment=False):
    self.args = args
    self.path = args.indir
    self.trimfreq = args.trimfreq
    self.trimmed_word2count, self.word2index, self.index2word, self.aspect2index, self.opinion2index = self.read_and_trim_vocab(self.path, self.trimfreq)
    self.rating_as_sentiment = rating_as_sentiment
    self.train_file = os.path.join(self.path, TRAIN_FILENAME)
    self.validation_file = os.path.join(self.path, VALIDATION_FILENAME)
    self.test_file = os.path.join(self.path, TEST_FILENAME)
    self.total_words = sum(self.trimmed_word2count.values())
    self.fds = []

  def read_and_trim_vocab(self, path, trimfreq):
    word2count = load_count(os.path.join(path, WORD_COUNTS_FILENAME))
    aspect2count = load_count(os.path.join(path, ASPECT_COUNTS_FILENAME))
    opinion2count = load_count(os.path.join(path, OPINION_COUNTS_FILENAME))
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
    trimmed_aspects = [aspect for aspect in aspect2count.keys() if aspect in word2index]
    trimmed_opinions = [opinion for opinion in opinion2count.keys() if opinion in word2index]
    aspect2index = to_dict(['<UNK>'] + trimmed_aspects)
    opinion2index = to_dict(['<UNK>'] + trimmed_opinions)
    return trimmed_word2count, word2index, index2word, aspect2index, opinion2index

  def get_data_group_by_sentence_len(self, path):
    data_by_sentence_len = {}
    with open(path, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, desc='Read data from {} into memory'.format(path)):
        if row['sentence_len'] not in data_by_sentence_len.keys():
          data_by_sentence_len[row['sentence_len']] = {'sentences': [], 'scores': [], 'aspects': [], 'aspects_w': [], 'aspects_pos': [], 'aspect_ids': [], 'aspect1hot': [], 'aspect_senti': [], 'random_aspect_senti': [], 'opinions': [], 'opinions_pos': [], 'item_ids': [], 'user_ids': [], 'ratings': []}
        sent_words = row['sentence'].split()
        assert(len(sent_words) > 1)
        sent_inds = []
        for word in sent_words:
          if word in self.word2index:
            ind = self.word2index[word]
          else:
            ind = self.word2index['<UNK>']
          sent_inds.append(ind)
        if self.rating_as_sentiment:
          score = float(row['overall'])
        else:
          score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
        aspect_index = self.aspect2index[row['aspect']] if row['aspect'] in self.aspect2index else self.aspect2index['<UNK>']
        aspect1hot = to_one_hot(aspect_index, len(self.aspect2index), score)
        data_by_sentence_len[row['sentence_len']]['sentences'].append(sent_inds)
        data_by_sentence_len[row['sentence_len']]['scores'].append([score])
        data_by_sentence_len[row['sentence_len']]['aspects'].append([row['aspect']])
        data_by_sentence_len[row['sentence_len']]['aspects_pos'].append([row['aspect_pos']])
        aspect_w = self.word2index[row['aspect']] if row['aspect'] in self.word2index else self.word2index['<UNK>']
        data_by_sentence_len[row['sentence_len']]['aspects_w'].append(aspect_w)
        # data_by_sentence_len[row['sentence_len']]['aspect_ids'].append([aspect_index])
        data_by_sentence_len[row['sentence_len']]['aspect1hot'].append(aspect1hot)
        data_by_sentence_len[row['sentence_len']]['aspect_senti'].append(aspect1hot * score)
        data_by_sentence_len[row['sentence_len']]['random_aspect_senti'].append(to_one_hot(np.random.choice(len(self.aspect2index)), len(self.aspect2index), np.random.random(1).astype(np.float32) * 4 + 1)) # score range from 1 to 5)
        data_by_sentence_len[row['sentence_len']]['opinions'].append([row['opinion']])
        data_by_sentence_len[row['sentence_len']]['opinions_pos'].append([row['opinion_pos']])
        # data_by_sentence_len[row['sentence_len']]['item_ids'].append([row['asin']])
        # data_by_sentence_len[row['sentence_len']]['user_ids'].append([row['reviewerID']])
        data_by_sentence_len[row['sentence_len']]['ratings'].append([row['overall']])
    return data_by_sentence_len

  def open(self, batchsize=100):
    self.fds = []
    with open(os.path.join(self.path, self.sent_counts_filename)) as f:
      for line in f:
        [filename, count] = line.strip().split()
        batches = int(math.ceil(float(count) / batchsize))
        fd = open(os.path.join(self.path, filename), 'r')
        reader = csv.DictReader(fd)
        self.fds = self.fds + [reader] * batches
    np.random.shuffle(self.fds)

  def read_batch(self, reader, batchsize, word2index):
    batch = {'sentences': [], 'scores': [], 'aspects': [], 'aspects_w': [], 'aspects_pos': [], 'aspect_ids': [], 'aspect1hot': [], 'aspect_senti': [], 'random_aspect_senti': [], 'opinions': [], 'opinions_pos': [], 'item_ids': [], 'user_ids': [], 'ratings': []}
    for row in reader:
      if len(batch['sentences']) >= batchsize: break
      sent_words = row['sentence'].split()
      assert(len(sent_words) > 1)
      sent_inds = []
      for word in sent_words:
        if word in word2index:
          ind = word2index[word]
        else:
          ind = word2index['<UNK>']
        sent_inds.append(ind)
      if self.rating_as_sentiment:
        score = float(row['overall'])
      else:
        score = float(row['score']) if len(row['score'].strip()) > 0 else 0.0
      aspect_index = self.aspect2index[row['aspect']] if row['aspect'] in self.aspect2index else self.aspect2index['<UNK>']
      aspect1hot = to_one_hot(aspect_index, len(self.aspect2index))
      batch['sentences'].append(sent_inds)
      batch['scores'].append([score])
      batch['aspects'].append([row['aspect']])
      batch['aspects_pos'].append([row['aspect_pos']])
      aspect_w = word2index[row['aspect']] if row['aspect'] in word2index else word2index['<UNK>']
      batch['aspects_w'].append(aspect_w)
      # batch['aspect_ids'].append([aspect_index])
      batch['aspect1hot'].append(aspect1hot)
      batch['aspect_senti'].append(aspect1hot * score)
      batch['random_aspect_senti'].append(to_one_hot(np.random.choice(len(self.aspect2index)), len(self.aspect2index), np.random.random(1).astype(np.float32) * 4 + 1)) # score range from 1 to 5)
      batch['opinions'].append([row['opinion']])
      batch['opinions_pos'].append([row['opinion_pos']])
      # batch['item_ids'].append([row['asin']])
      # batch['user_ids'].append([row['reviewerID']])
      batch['ratings'].append([row['overall']])
    return batch

  def batch_iter(self, batchsize=100):
    for fd in self.fds:
      batch = self.read_batch(fd, batchsize, self.word2index)
      if len(batch['sentences']) > 0:
        yield batch
    yield {}

  def get_train_data(self):
    return self.get_data_group_by_sentence_len(self.train_file)

  def get_validation_data(self):
    return self.get_data_group_by_sentence_len(self.validation_file)

  def get_test_data(self):
    return self.get_data_group_by_sentence_len(self.test_file)

  def get_aspect_opinions(self):
    aspect_opinions = {}
    with open(self.train_file, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, desc='Getting aspect-opinion pairs at {}'.format(self.train_file)):
        aspect, opinion = row['aspect'], row['opinion']
        if aspect not in aspect_opinions:
          aspect_opinions[aspect] = []
        if opinion not in aspect_opinions[aspect]:
          aspect_opinions[aspect].append(opinion)
    return aspect_opinions

if __name__ == '__main__':
  import sys
  loader = DataLoader(sys.argv[1], int(sys.argv[2]))
  print(loader.aspects)
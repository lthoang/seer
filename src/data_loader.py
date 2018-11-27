from util import *
from defs import *
from data_preparation import read_and_trim_vocab
from tqdm import tqdm
from chainer import cuda
import os
import csv
import math
import numpy as np

class DataLoader():
  sent_counts_filename = SENT_COUNTS_FILENAME
  def __init__(self, path, word2count, word2index, aspect2index, opinion2index, aspect_opinions={}, src_aspect_score='aspect_score_efm'):
    self.path = path
    self.word2count = word2count
    self.total_words = sum(word2count.values())
    self.word2index = word2index
    self.index2word = {v:k for k,v in self.word2index.items()}
    self.aspect2index = aspect2index
    self.opinion2index = aspect2index
    self.aspect_opinions = aspect_opinions
    self.src_aspect_score = src_aspect_score
    self.fds = []

  def data_group_by_sentence_len(self, data_file_path):
    data_by_sentence_len = {}
    with open(data_file_path, 'r') as f:
      reader = csv.DictReader(f)
      for row in tqdm(reader, desc='Read data from {} into memory'.format(data_file_path)):
        if row['sentence_len'] not in data_by_sentence_len.keys():
          data_by_sentence_len[row['sentence_len']] = {'sentences': [], 'scores': [], 'aspects': [], 'aspects_w': [], 'aspects_pos': [], 'aspect_ids': [], 'aspect1hot': [], 'aspect_senti': [], 'random_aspect_senti': [], 'opinions': [], 'opinions_pos': [], 'opinions_w': [], 'item_ids': [], 'user_ids': [], 'ratings': []}
        sent_words = row['sentence'].split()
        assert(len(sent_words) > 1)
        sent_inds = []
        for word in sent_words:
          if word in self.word2index:
            ind = self.word2index[word]
          else:
            ind = self.word2index['<UNK>']
          sent_inds.append(ind)
        score = float(row[self.src_aspect_score]) if len(row[self.src_aspect_score].strip()) > 0 else 0.0
        aspect_index = self.aspect2index[row['aspect']] if row['aspect'] in self.aspect2index else self.aspect2index['<UNK>']
        aspect1hot = to_one_hot(aspect_index, len(self.aspect2index))
        data_by_sentence_len[row['sentence_len']]['sentences'].append(sent_inds)
        data_by_sentence_len[row['sentence_len']]['scores'].append([score])
        data_by_sentence_len[row['sentence_len']]['aspects'].append(row['aspect'])
        data_by_sentence_len[row['sentence_len']]['aspects_pos'].append(row['aspect_pos'])
        aspect_w = self.word2index[row['aspect']] if row['aspect'] in self.word2index else self.word2index['<UNK>']
        data_by_sentence_len[row['sentence_len']]['aspects_w'].append(aspect_w)
        # data_by_sentence_len[row['sentence_len']]['aspect_ids'].append([aspect_index])
        data_by_sentence_len[row['sentence_len']]['aspect1hot'].append(aspect1hot)
        data_by_sentence_len[row['sentence_len']]['aspect_senti'].append(aspect1hot * score)
        data_by_sentence_len[row['sentence_len']]['random_aspect_senti'].append(to_one_hot(np.random.choice(len(self.aspect2index)), len(self.aspect2index), np.random.random(1).astype(np.float32) * 4 + 1)) # score range from 1 to 5)
        data_by_sentence_len[row['sentence_len']]['opinions'].append(row['opinion'])
        data_by_sentence_len[row['sentence_len']]['opinions_pos'].append(row['opinion_pos'])
        opinion_w = self.word2index[row['opinion']] if row['opinion'] in self.word2index else self.word2index['<UNK>']
        data_by_sentence_len[row['sentence_len']]['opinions_w'].append(opinion_w)
        # data_by_sentence_len[row['sentence_len']]['item_ids'].append(row['asin'])
        # data_by_sentence_len[row['sentence_len']]['user_ids'].append(row['reviewerID'])
        data_by_sentence_len[row['sentence_len']]['ratings'].append(row['overall'])
    return data_by_sentence_len

  def get_data(self, data_file_path):
    return self.data_group_by_sentence_len(data_file_path)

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
    batch = {'sentences': [], 'scores': [], 'aspects': [], 'aspects_w': [], 'aspects_pos': [], 'aspect_ids': [], 'aspect1hot': [], 'aspect_senti': [], 'random_aspect_senti': [], 'opinions': [], 'opinions_pos': [], 'opinions_w': [], 'item_ids': [], 'user_ids': [], 'ratings': []}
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
      score = float(row[self.src_aspect_score]) if len(row[self.src_aspect_score].strip()) > 0 else 0.0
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
      batch['opinions'].append(row['opinion'])
      batch['opinions_pos'].append(row['opinion_pos'])
      opinion_w = word2index[row['opinion']] if row['opinion'] in word2index else word2index['<UNK>']
      batch['opinions_w'].append(opinion_w)
      # batch['item_ids'].append(row['asin'])
      # batch['user_ids'].append(row['reviewerID'])
      batch['ratings'].append(row['overall'])
    return batch

  def batch_iter(self, batchsize=100):
    for fd in self.fds:
      batch = self.read_batch(fd, batchsize, self.word2index)
      if len(batch['sentences']) > 0:
        yield batch
    yield {}

if __name__ == '__main__':
  import sys
  corpus_dir = sys.argv[1]
  trimmed_word2count, word2index, aspect2index, opinion2index = read_and_trim_vocab(corpus_dir, int(sys.argv[2]))
  loader = DataLoader(word2index, aspect2index, opinion2index)
  data = loader.get_data(os.path.join(corpus_dir, TRAIN_FILENAME))
  print(len(data))
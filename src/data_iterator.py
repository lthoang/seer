import numpy as np
import chainer
from random_seed import set_random_seed

class SentenceByLengthIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True, random_seed=0):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
    set_random_seed(random_seed)
    self.length_order = np.random.permutation(len(self.sent_lengths)).astype(np.int32)
    self.current_length_pos = 0
    self.current_df = np.array(self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]['sentences']).astype(np.int32)
    self.df_order = np.random.permutation(len(self.current_df)).astype(np.int32)
    self.current_position = 0
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = sum([len(sentences_by_len['sentences']) for sentences_by_len in self.dataset.values()])
    self.current_data_count = 0

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    i = self.current_position
    i_end = i + self.batchsize
    position = self.df_order[i:i_end]
    next_batch = self.current_df.take(position, 0)
    if i_end >= len(self.df_order):
      self.current_length_pos += 1
      if self.current_length_pos >= len(self.length_order):
        np.random.shuffle(self.length_order)
        self.epoch += 1
        self.is_new_epoch = True
        self.current_length_pos = 0
        self.current_data_count = 0
      else:
        self.is_new_epoch = False
        self.current_data_count += len(position)
      self.current_df = np.array(self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]['sentences']).astype(np.int32)
      self.df_order = np.random.permutation(len(self.current_df)).astype(np.int32)
      self.current_position = 0
    else:
      self.is_new_epoch = False
      self.current_position = i_end
      self.current_data_count += self.batchsize

    return next_batch

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch - serializer('is_new_epoch', self.is_new_epoch)

class SentimentSentenceByLengthIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True, random_seed=0):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
    set_random_seed(random_seed)
    self.length_order = np.random.permutation(len(self.sent_lengths)).astype(np.int32)
    self.current_length_pos = 0
    self.current_df = self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]
    self.current_df_sentences = np.array(self.current_df['sentences']).astype(np.int32)
    self.current_df_scores = np.array(self.current_df['scores']).astype(np.float32)
    self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
    self.current_position = 0
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = sum([len(sub['sentences']) for sub in self.dataset.values()])
    self.current_data_count = 0

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    i = self.current_position
    i_end = i + self.batchsize
    position = self.df_order[i:i_end]
    sentences = self.current_df_sentences.take(position, 0)
    scores = self.current_df_scores.take(position, 0)
    if i_end >= len(self.df_order):
      self.current_length_pos += 1
      if self.current_length_pos >= len(self.length_order):
        np.random.shuffle(self.length_order)
        self.epoch += 1
        self.is_new_epoch = True
        self.current_length_pos = 0
        self.current_data_count = 0
      else:
        self.is_new_epoch = False
        self.current_data_count += len(position)
      self.current_df = self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]
      self.current_df_sentences = np.array(self.current_df['sentences']).astype(np.int32)
      self.current_df_scores = np.array(self.current_df['scores']).astype(np.float32)

      self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
      self.current_position = 0
    else:
      self.is_new_epoch = False
      self.current_position = i_end
      self.current_data_count += self.batchsize

    return sentences, scores

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch - serializer('is_new_epoch', self.is_new_epoch)
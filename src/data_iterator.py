import numpy as np
import chainer

class SentenceIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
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
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

class Aspect1HotSentimentSentenceIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
    self.length_order = np.random.permutation(len(self.sent_lengths)).astype(np.int32)
    self.current_length_pos = 0
    self.current_df = self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]
    self.current_df_sentences, self.current_df_aspect_vec = self.get_df()
    self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
    self.current_position = 0
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = sum([len(sub['sentences']) for sub in self.dataset.values()])
    self.current_data_count = 0

  def get_df(self):
    df_sentences = np.array(self.current_df['sentences']).astype(np.int32)
    df_scores = np.array(self.current_df['aspect_vecs']).astype(np.float32)
    return df_sentences, df_scores

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    i = self.current_position
    i_end = i + self.batchsize
    position = self.df_order[i:i_end]
    sentences = self.current_df_sentences.take(position, 0)
    aspect_vecs = self.current_df_aspect_vec.take(position, 0)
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
      self.current_df_sentences, self.current_df_aspect_vec = self.get_df()

      self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
      self.current_position = 0
    else:
      self.is_new_epoch = False
      self.current_position = i_end
      self.current_data_count += self.batchsize

    return sentences, aspect_vecs

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

class AspectSentimentSentenceIterator(chainer.dataset.Iterator):
  def __init__(self, dataset, batchsize, repeat=True):
    self.dataset = dataset
    self.batchsize = batchsize
    self._repeat = repeat
    self.sent_lengths = list(dataset.keys())
    self.length_order = np.random.permutation(len(self.sent_lengths)).astype(np.int32)
    self.current_length_pos = 0
    self.current_df = self.dataset[self.sent_lengths[self.length_order[self.current_length_pos]]]
    self.current_df_sentences, self.current_df_aspects, self.current_df_scores = self.get_df()
    self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
    self.current_position = 0
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = sum([len(sub['sentences']) for sub in self.dataset.values()])
    self.current_data_count = 0

  def get_df(self):
    df_sentences = np.array(self.current_df['sentences']).astype(np.int32)
    df_aspects = np.array(self.current_df['aspects_w']).astype(np.float32)
    df_scores = np.array(self.current_df['scores']).astype(np.float32)
    return df_sentences, df_aspects, df_scores

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    i = self.current_position
    i_end = i + self.batchsize
    position = self.df_order[i:i_end]
    sentences = self.current_df_sentences.take(position, 0)
    aspects = self.current_df_aspects.take(position, 0)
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
      self.current_df_sentences, self.current_df_aspects, self.current_df_scores = self.get_df()

      self.df_order = np.random.permutation(len(self.current_df_sentences)).astype(np.int32)
      self.current_position = 0
    else:
      self.is_new_epoch = False
      self.current_position = i_end
      self.current_data_count += self.batchsize

    return sentences, aspects, scores

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

class SentenceDynamicIterator(chainer.dataset.Iterator):
  def __init__(self, data_loader, batchsize, repeat=True):
    self.data_loader = data_loader
    self.batchsize = batchsize
    self.data_loader.open(batchsize)
    self._repeat = repeat
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = self.data_loader.total_words
    self.current_data_count = 0
    self.df = self.data_loader.batch_iter(self.batchsize)
    self.current_data = next(self.df)

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    sentences = np.array(self.current_data['sentences']).astype(np.int32)
    self.current_data_count += len(sentences) * len(sentences[0])
    self.current_data = next(self.df)
    if not self.current_data:
      self.epoch += 1
      self.is_new_epoch = True
      self.current_data_count = 0
      self.data_loader.open(self.batchsize)
      self.df = self.data_loader.batch_iter(self.batchsize)
      self.current_data = next(self.df)
    else:
      self.is_new_epoch = False

    return sentences

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

class Aspect1HotSentimentSentenceDynamicIterator(chainer.dataset.Iterator):
  def __init__(self, data_loader, batchsize, repeat=True):
    self.data_loader = data_loader
    self.batchsize = batchsize
    self.data_loader.open(batchsize)
    self._repeat = repeat
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = self.data_loader.total_words
    self.current_data_count = 0
    self.df = self.data_loader.batch_iter(self.batchsize)
    self.current_data = next(self.df)

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    sentences = np.array(self.current_data['sentences']).astype(np.int32)
    aspect_vecs = np.array(self.current_data['aspect_vecs']).astype(np.float32)
    self.current_data_count += len(sentences) * len(sentences[0])
    self.current_data = next(self.df)
    if not self.current_data:
      self.epoch += 1
      self.is_new_epoch = True
      self.current_data_count = 0
      self.data_loader.open(self.batchsize)
      self.df = self.data_loader.batch_iter(self.batchsize)
      self.current_data = next(self.df)
    else:
      self.is_new_epoch = False

    return sentences, aspect_vecs

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

class AspectSentimentSentenceDynamicIterator(chainer.dataset.Iterator):
  def __init__(self, data_loader, batchsize, repeat=True):
    self.data_loader = data_loader
    self.batchsize = batchsize
    self.data_loader.open(batchsize)
    self._repeat = repeat
    self.epoch = 0
    self.is_new_epoch = False
    self.total_data_count = self.data_loader.total_words
    self.current_data_count = 0
    self.df = self.data_loader.batch_iter(self.batchsize)
    self.current_data = next(self.df)

  def __next__(self):
    if not self._repeat and self.epoch > 0:
      raise StopIteration

    sentences = np.array(self.current_data['sentences']).astype(np.int32)
    aspects = np.array(self.current_data['aspects_w']).astype(np.float32)
    scores = np.array(self.current_data['scores']).astype(np.float32)
    self.current_data_count += len(sentences) * len(sentences[0])
    self.current_data = next(self.df)
    if not self.current_data:
      self.epoch += 1
      self.is_new_epoch = True
      self.current_data_count = 0
      self.data_loader.open(self.batchsize)
      self.df = self.data_loader.batch_iter(self.batchsize)
      self.current_data = next(self.df)
    else:
      self.is_new_epoch = False

    return sentences, aspects, scores

  @property
  def epoch_detail(self):
    return self.epoch + float(self.current_data_count) / self.total_data_count

  def serializer(self, serializer):
    self.current_data_count = serializer('current_position', self.current_data_count)
    self.epoch = serializer('epoch', self.epoch)
    self.is_new_epoch = serializer('is_new_epoch', self.is_new_epoch)

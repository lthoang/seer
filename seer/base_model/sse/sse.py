from __future__ import division
import os
import time
import torch
import pickle as pkl
import argparse
import torch.nn as nn
from torch import optim
from .torch_util import auto_rnn_bilstm, max_along_time, readQuoradata
from torch.autograd import Variable
from datetime import timedelta
from collections import OrderedDict, Counter
import numpy as np
from torchtext.vocab import load_word_vectors


PAD_TOK = '<pad>'
UNK_TOK = '<unk>'
NUM_CLASS = 2  # (duplication, not duplication)
NON_IDENTICAL_LABEL = 0


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str,
                        help='Input directory')
    parser.add_argument('-o', '--out', type=str,
                        default='dist',
                        help='Output directory')
    parser.add_argument('-v', '--vocab', type=str,
                        help='Vocab file')
    parser.add_argument('-m', '--model', type=str,
                        default=None, help='Model file')
    parser.add_argument('-e', '--epoch', type=int,
                        default=100, help='Max iteration')
    parser.add_argument('-b', '--batch_size', type=int,
                        default=32, help='Batch size')
    parser.add_argument('-lr', '--learning_rate', type=float,
                        default=2e-4, help='Start learning rate')
    parser.add_argument('-em', '--embedding_dir', type=str)
    parser.add_argument('-rs', '--seed', type=int,
                        default=6, help='Random seed value')
    parser.add_argument('--verbose', action='store_true')
    return parser.parse_args()


class StackBiLSTMMaxout(nn.Module):
    def __init__(self, h_size, v_size=10, d=300, mlp_d=1600, dropout_r=0.1,
                 max_l=60, num_class=2, verbose=False):
        super(StackBiLSTMMaxout, self).__init__()
        self.Embd = nn.Embedding(v_size, d)

        self.lstm = nn.LSTM(input_size=d, hidden_size=h_size[0],
                            num_layers=1, bidirectional=True)

        self.lstm_1 = nn.LSTM(input_size=(d + h_size[0] * 2),
                              hidden_size=h_size[1],
                              num_layers=1, bidirectional=True)

        self.lstm_2 = nn.LSTM(input_size=(d + (h_size[0] + h_size[1]) * 2),
                              hidden_size=h_size[2],
                              num_layers=1, bidirectional=True)

        self.max_l = max_l
        self.h_size = h_size

        self.mlp_1 = nn.Linear(h_size[2] * 2 * 4, mlp_d)
        self.mlp_2 = nn.Linear(mlp_d, mlp_d)
        self.sm = nn.Linear(mlp_d, num_class)

        self.classifier = nn.Sequential(*[self.mlp_1, nn.ReLU(),
                                          nn.Dropout(dropout_r),
                                          self.mlp_2, nn.ReLU(),
                                          nn.Dropout(dropout_r),
                                          self.sm])
        self.verbose = verbose
        if self.verbose:
            print('Init %s' % self.__class__.__name__)

    def display(self):
        for param in self.parameters():
            print(param.data.size())

    def forward(self, s1, l1, s2, l2):
        if self.max_l:
            l1 = l1.clamp(max=self.max_l)
            l2 = l2.clamp(max=self.max_l)
            if s1.size(0) > self.max_l:
                s1 = s1[:self.max_l, :]
            if s2.size(0) > self.max_l:
                s2 = s2[:self.max_l, :]

        p_s1 = self.Embd(s1)
        p_s2 = self.Embd(s2)

        s1_layer1_out = auto_rnn_bilstm(self.lstm, p_s1, l1)
        s2_layer1_out = auto_rnn_bilstm(self.lstm, p_s2, l2)

        # Length truncate
        len1 = s1_layer1_out.size(0)
        len2 = s2_layer1_out.size(0)
        p_s1 = p_s1[:len1, :, :]  # [T, B, D]
        p_s2 = p_s2[:len2, :, :]  # [T, B, D]

        # Using residual connection
        s1_layer2_in = torch.cat([p_s1, s1_layer1_out], dim=2)
        s2_layer2_in = torch.cat([p_s2, s2_layer1_out], dim=2)

        s1_layer2_out = auto_rnn_bilstm(
            self.lstm_1, s1_layer2_in, l1)
        s2_layer2_out = auto_rnn_bilstm(
            self.lstm_1, s2_layer2_in, l2)

        s1_layer3_in = torch.cat([p_s1, s1_layer1_out, s1_layer2_out], dim=2)
        s2_layer3_in = torch.cat([p_s2, s2_layer1_out, s2_layer2_out], dim=2)

        s1_layer3_out = auto_rnn_bilstm(
            self.lstm_2, s1_layer3_in, l1)
        s2_layer3_out = auto_rnn_bilstm(
            self.lstm_2, s2_layer3_in, l2)

        s1_layer3_maxout = max_along_time(s1_layer3_out, l1)
        s2_layer3_maxout = max_along_time(s2_layer3_out, l2)

        # Only use the last layer
        features = torch.cat([s1_layer3_maxout, s2_layer3_maxout,
                              torch.abs(s1_layer3_maxout - s2_layer3_maxout),
                              s1_layer3_maxout * s2_layer3_maxout], dim=1)

        out = self.classifier(features)
        return out


def create_batch(data, from_index, to_index, word2id):
    if to_index > len(data):
        to_index = len(data)
    lsize, rsize = 0, 0
    lsize_list, rsize_list = [], []
    for i in range(from_index, to_index):
        length = len(data[i][0])
        lsize_list.append(length)
        if length > lsize:
            lsize = length
        length = len(data[i][1])
        rsize_list.append(length)
        if length > rsize:
            rsize = length

    left_sents, right_sents, labels = [], [], []
    for i in range(from_index, to_index):
        lsent = data[i][0]
        lsent = lsent + [PAD_TOK for k in range(lsize - len(lsent))]
        left_sents.append([word2id.get(word, word2id[UNK_TOK])
                           for word in lsent])
        rsent = data[i][1]
        rsent = rsent + [PAD_TOK for k in range(rsize - len(rsent))]
        right_sents.append([word2id.get(word, word2id[UNK_TOK])
                            for word in rsent])
        labels.append(data[i][2])

    left_sents = Variable(torch.LongTensor(left_sents))
    right_sents = Variable(torch.LongTensor(right_sents))
    labels = Variable(torch.LongTensor(labels))
    lsize_list = torch.LongTensor(lsize_list)
    rsize_list = torch.LongTensor(rsize_list)

    if torch.cuda.is_available():
        left_sents = left_sents.cuda()
        right_sents = right_sents.cuda()
        labels = labels.cuda()
        lsize_list = lsize_list.cuda()
        rsize_list = rsize_list.cuda()
    return left_sents, right_sents, labels, lsize_list, rsize_list


def make_vocab(data):
    word2id = OrderedDict()
    word2id[PAD_TOK] = 0
    word2id[UNK_TOK] = 1

    vocab_counter = Counter()
    for left, right, _ in data:
        vocab_counter.update(left)
        vocab_counter.update(right)

    for word, _ in vocab_counter.most_common():
        word2id[word] = len(word2id)

    return word2id, len(word2id)


def load_vocab(path):
    with open(path, 'rb') as f:
        word2id = pkl.load(f)
    return word2id, len(word2id)


def sse_reader(model_path, word2id, n_vocab, verbose=False):
    model = StackBiLSTMMaxout(h_size=[512, 1024, 2048],
                              v_size=n_vocab,
                              d=300,
                              mlp_d=1600,
                              dropout_r=0.1,
                              max_l=60,
                              num_class=NUM_CLASS,
                              verbose=verbose)

    if torch.cuda.is_available():
        if verbose:
            print('CUDA is available!')
        model.load_state_dict(torch.load(model_path))
        model.eval()
        model.cuda()
    else:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))

    return model


def compute_cost(data, model, word2id, batch_size=32, verbose=False):
    costs = OrderedDict()  # [(id, cost)]

    batch_i = 0
    while batch_i < len(data):
        left_sents, right_sents, labels, lsize_list, rsize_list = create_batch(
            data, batch_i, batch_i + batch_size, word2id)
        left_sents = torch.transpose(left_sents, 0, 1)
        right_sents = torch.transpose(right_sents, 0, 1)
        output = model(left_sents, lsize_list, right_sents, rsize_list)
        result = output.data.cpu()
        result = torch.softmax(result, 1).numpy()
        for i in range(len(result)):
            costs[batch_i + i] = result[i][NON_IDENTICAL_LABEL]
        batch_i += len(labels)
        if verbose:
            print('Processed: {}'.format(batch_i))
    return costs


def evaluate(model, data, word2id, batch_size=32, verbose=False):
    criterion = nn.CrossEntropyLoss()
    start_time = time.time()
    n_correct = 0
    accumulated_loss = 0
    batch_i = 0
    while batch_i < len(data):
        left_sents, right_sents, labels, lsize_list, rsize_list = create_batch(
            data, batch_i, batch_i + batch_size, word2id)
        left_sents = torch.transpose(left_sents, 0, 1)
        right_sents = torch.transpose(right_sents, 0, 1)
        batch_i += len(labels)
        output = model(left_sents, lsize_list, right_sents, rsize_list)
        result = output.data.cpu()
        loss = criterion(output, labels)
        result = torch.softmax(result, 1).numpy()
        accumulated_loss += loss.item()
        a = np.argmax(result, axis=1)
        b = labels.data.cpu().numpy()
        n_correct += np.sum(a == b)

    elapsed_time = time.time() - start_time
    n_total = len(data)
    accuracy = n_correct / n_total

    result = {'loss': accumulated_loss,
              'n_correct': n_correct,
              'n_total': n_total,
              'accuracy': accuracy,
              'elapsed_time': elapsed_time}

    if verbose:
        print('Loss %.4f, Accuracy %.4f, Time %s' % (
            result['loss'], result['accuracy'], str(timedelta(seconds=result['elapsed_time']))))
    return result


def train(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)

    torch.manual_seed(args.seed)

    train_pairs = readQuoradata(os.path.join(args.indir, 'train'))
    dev_pairs = readQuoradata(os.path.join(args.indir, 'dev'))
    test_pairs = readQuoradata(os.path.join(args.indir, 'test'))

    print('# of train pairs: %d' % len(train_pairs))
    print('# of dev pairs: %d' % len(dev_pairs))
    print('# of test pairs: %d' % len(test_pairs))

    word2id, n_vocab = make_vocab(train_pairs)
    with open(os.path.join(args.out, 'vocab.pkl'), 'wb') as f:
        pkl.dump(word2id, f, protocol=pkl.HIGHEST_PROTOCOL)

    wv_dict, wv_arr, wv_size = load_word_vectors(
        args.embedding_dir, 'glove.840B', 300)
    pretrained_emb = []
    for word in word2id:
        word_vec = wv_arr[wv_dict[word]].numpy(
        ) if word in wv_dict else np.random.uniform(-0.05, 0.05, size=[300])
        pretrained_emb.append(word_vec)
    pretrained_emb = np.stack(pretrained_emb)
    assert pretrained_emb.shape == (n_vocab, 300)

    model = StackBiLSTMMaxout(h_size=[512, 1024, 2048],
                              v_size=n_vocab,
                              d=300,
                              mlp_d=1600,
                              dropout_r=0.1,
                              max_l=60,
                              num_class=NUM_CLASS,
                              verbose=args.verbose)

    if torch.cuda.is_available():
        pretrained_emb = torch.Tensor(pretrained_emb).cuda()
    else:
        pretrained_emb = torch.Tensor(pretrained_emb)
    model.Embd.weight.data = pretrained_emb

    if torch.cuda.is_available():
        model.cuda()

    start_lr = args.learning_rate
    batch_size = args.batch_size
    optimizer = optim.Adam(model.parameters(), lr=start_lr)
    criterion = nn.CrossEntropyLoss()
    if args.verbose:
        print('start training...')
    best_dev_loss = float('inf')

    for epoch in range(args.epoch):
        batch_counter = 0
        accumulated_loss = 0
        start_time = time.time()
        i_decay = epoch / 2
        lr = start_lr / (2 ** i_decay)
        print('lr: %f' % lr)
        train_pairs = np.array(train_pairs)
        rand_idx = np.random.permutation(len(train_pairs))
        train_pairs = train_pairs[rand_idx]
        batch_i = 0
        n_correct = 0
        n_total = 0
        while batch_i < len(train_pairs):
            model.train()
            left_sents, right_sents, labels, lsize_list, rsize_list = create_batch(
                train_pairs, batch_i, batch_i + batch_size, word2id)
            batch_i += len(labels)
            n_total = batch_i
            left_sents = torch.transpose(left_sents, 0, 1)
            right_sents = torch.transpose(right_sents, 0, 1)
            output = model(left_sents, lsize_list, right_sents, rsize_list)
            result = output.data.cpu().numpy()
            a = np.argmax(result, axis=1)
            b = labels.data.cpu().numpy()
            n_correct += np.sum(a == b)
            loss = criterion(output, labels)
            optimizer.zero_grad()
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            loss.backward()
            optimizer.step()
            batch_counter += 1
            accumulated_loss += loss.item()

        elapsed_time = time.time() - start_time
        print('Epoch ' + str(epoch) + ' finished within ' +
              str(timedelta(seconds=elapsed_time)))
        print('\t train loss: %.4f \t train accuracy: %.4f' %
              (accumulated_loss, (n_correct / n_total)))

        # Validation
        print('Validation')
        dev_result = evaluate(model, dev_pairs, word2id, batch_size=args.batch_size, verbose=args.verbose)

        # if accumulated_loss < best_dev_loss:
        if dev_result['loss'] < best_dev_loss:
            ckpt_path = os.path.join(args.out, 'model_%d.pkl' % (epoch))
            best_dev_loss = dev_result['loss']
            torch.save(model.state_dict(), ckpt_path)
            print('best dev loss %.4f, checkpoint saved at %s' % (best_dev_loss, ckpt_path))

        # Test
        print('Test')
        test_result = evaluate(model, test_pairs, word2id, batch_size=args.batch_size, verbose=args.verbose)


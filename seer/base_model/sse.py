from __future__ import division
import os
import sys
import time
import torch
import random
import pickle
import argparse
from . import torch_util
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import optim
from .torch_util import *
from datetime import datetime
from datetime import timedelta
from collections import Counter, OrderedDict

PAD_TOKEN = '<pad>'
UNK_TOKEN = '<unk>'
NUM_CLASS = 2


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str,
                        help='Input directory containing sentence pairs for testing')
    parser.add_argument('-v', '--vocab', type=str,
                        default=None, help='Vocab pickle file')
    parser.add_argument('-m', '--model', type=str,
                        default=None, help='Model file')
    parser.add_argument('-rs', '--seed', type=int,
                        default=6, help='Random seed value')

    return parser.parse_args()


class StackBiLSTMMaxout(nn.Module):
    def __init__(self, h_size, v_size=10, d=300, mlp_d=1600, dropout_r=0.1, max_l=60, num_class=2, verbose=False):
        super(StackBiLSTMMaxout, self).__init__()
        self.Embd = nn.Embedding(v_size, d)

        self.lstm = nn.LSTM(input_size=d, hidden_size=h_size[0],
                            num_layers=1, bidirectional=True)

        self.lstm_1 = nn.LSTM(input_size=(d + h_size[0] * 2), hidden_size=h_size[1],
                              num_layers=1, bidirectional=True)

        self.lstm_2 = nn.LSTM(input_size=(d + (h_size[0] + h_size[1]) * 2), hidden_size=h_size[2],
                              num_layers=1, bidirectional=True)

        self.max_l = max_l
        self.h_size = h_size

        self.mlp_1 = nn.Linear(h_size[2] * 2 * 4, mlp_d)
        self.mlp_2 = nn.Linear(mlp_d, mlp_d)
        self.sm = nn.Linear(mlp_d, num_class)

        self.classifier = nn.Sequential(*[self.mlp_1, nn.ReLU(), nn.Dropout(dropout_r),
                                          self.mlp_2, nn.ReLU(), nn.Dropout(dropout_r),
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
        lsent = lsent + [PAD_TOKEN for k in range(lsize - len(lsent))]
        left_sents.append([word2id.get(word, word2id.get(UNK_TOKEN))
                           for word in lsent])
        rsent = data[i][1]
        rsent = rsent + [PAD_TOKEN for k in range(rsize - len(rsent))]
        right_sents.append(
            [word2id.get(word, word2id.get(UNK_TOKEN)) for word in rsent])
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


def load_vocab(vocab_path):
    with open(vocab_path, 'rb') as f:
        tokens, word2id = pickle.load(f)
    return tokens, word2id


def sse_reader(model_path, tokens, word2id, seed=6, verbose=False):
    torch.manual_seed(seed)

    model = StackBiLSTMMaxout(h_size=[512, 1024, 2048],
                              v_size=len(tokens),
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

    test_batch_i = 0
    pred = []
    gold = []
    while test_batch_i < len(data):
        left_sents, right_sents, labels, lsize_list, rsize_list = create_batch(
            data, test_batch_i, test_batch_i+batch_size, word2id)
        left_sents = torch.transpose(left_sents, 0, 1)
        right_sents = torch.transpose(right_sents, 0, 1)
        output = model(left_sents, lsize_list, right_sents, rsize_list)
        result = output.data.cpu()
        result = torch.softmax(result, 1).numpy()
        for i in range(len(result)):
            costs[test_batch_i + i] = result[i][0]
        test_batch_i += len(labels)
        if verbose:
            print('Processed: {}'.format(test_batch_i))
    return costs


def evaluate(args):
    tokens, word2id = load_vocab(args.vocab)
    model = sse_reader(args.model, tokens, word2id, args.seed)

    test_pairs = readQuoradata(args.indir)

    batch_size = 32

    criterion = nn.CrossEntropyLoss()

    # Test
    start_time = time.time()
    test_batch_index = 0
    test_num_correct = 0
    msg = ''
    accumulated_loss = 0
    test_batch_i = 0
    pred = []
    gold = []
    while test_batch_i < len(test_pairs):
        left_sents, right_sents, labels, lsize_list, rsize_list = create_batch(
            test_pairs, test_batch_i, test_batch_i+batch_size, word2id)
        left_sents = torch.transpose(left_sents, 0, 1)
        right_sents = torch.transpose(right_sents, 0, 1)
        test_batch_i += len(labels)
        output = model(left_sents, lsize_list, right_sents, rsize_list)
        result = output.data.cpu()
        loss = criterion(output, labels)
        result = torch.softmax(result, 1).numpy()
        accumulated_loss += loss.item()
        a = np.argmax(result, axis=1)
        b = labels.data.cpu().numpy()
        test_num_correct += np.sum(a == b)

    elapsed_time = time.time() - start_time
    print('Test finished within ' + str(timedelta(seconds=elapsed_time)))
    msg += '\t test loss: %.4f' % accumulated_loss
    test_acc = test_num_correct / len(test_pairs)
    msg += '\t test accuracy: %.4f' % test_acc
    print(msg)

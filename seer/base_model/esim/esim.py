
from torchtext.vocab import load_word_vectors
from .data_iterator import TextIterator, transform
import argparse
import torch
import numpy as np
import pickle as pkl
import os
from .nn import ESIM
from .util import *
from torch.autograd import Variable
from tqdm import tqdm
import time
from datetime import timedelta
from collections import OrderedDict


SOURCE_FILENAME = 'source.txt'
TARGET_FILENAME = 'target.txt'
LABEL_FILENAME = 'label.txt'
VOCAB_FILENAME = 'vocab.pkl'
WV_TYPE = 'glove.840B'
NUM_CLASS = 3
CONTRADICTION_LABEL = 2


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str, help='Input directory')
    parser.add_argument('-o', '--out', type=str, help='Output directory')
    parser.add_argument('-m', '--model_path', type=str,
                        help='Trained model file path')
    parser.add_argument('-b', '--batch-size', type=int, default=32)
    parser.add_argument('-u', '--unit', type=int,
                        default=300, help='Word dimension')
    parser.add_argument('-v', '--vocab_path', type=str)
    parser.add_argument('-em', '--embedding_dir', type=str)
    parser.add_argument('-max_len', '--max_length', type=int, default=500)
    parser.add_argument('-rs', '--seed', type=int, default=6)
    return parser.parse_args()


def compute_contradiction_scores(data, model, word2id, n_vocab, batch_size=32, verbose=False):
    # data is a list of tuples [(x1, x2, y), (x1, x2, y)]
    scores = OrderedDict()  # [(idx, cost)]

    batch_i = 0
    while batch_i < len(data):
        x1, x2, y = [list(batch)
                     for batch in zip(*data[batch_i:batch_i+batch_size])]

        x1, x1_mask, x2, x2_mask, y = prepare_data(x1, x2, y)

        with torch.no_grad():
            output = model(x1, x1_mask, x2, x2_mask)
        result = output.data.cpu()
        result = torch.softmax(result, 1).numpy()
        for i in range(len(result)):
            scores[batch_i + i] = result[i][CONTRADICTION_LABEL]
        batch_i += len(y)
        if verbose:
            print('Processed: {}'.format(batch_i))
    return scores


def load_vocab(path):
    with open(path, 'rb') as f:
        word2id = pkl.load(f)
    return word2id, len(word2id)


def prepare_data(seqs_x, seqs_y, labels, maxlen=None):
    lengths_x = [len(s) for s in seqs_x]
    lengths_y = [len(s) for s in seqs_y]

    if maxlen is not None:
        new_seqs_x = []
        new_seqs_y = []
        new_lengths_x = []
        new_lengths_y = []
        new_labels = []
        for l_x, s_x, l_y, s_y, l in zip(lengths_x, seqs_x, lengths_y, seqs_y, labels):
            if l_x < maxlen and l_y < maxlen:
                new_seqs_x.append(s_x)
                new_lengths_x.append(l_x)
                new_seqs_y.append(s_y)
                new_lengths_y.append(l_y)
                new_labels.append(l)
        lengths_x = new_lengths_x
        seqs_x = new_seqs_x
        lengths_y = new_lengths_y
        seqs_y = new_seqs_y
        labels = new_labels

        if len(lengths_x) < 1 or len(lengths_y) < 1:
            return None, None, None, None, None

    n_samples = len(seqs_x)
    maxlen_x = np.max(lengths_x)
    maxlen_y = np.max(lengths_y)

    x = np.zeros((maxlen_x, n_samples)).astype('int64')
    y = np.zeros((maxlen_y, n_samples)).astype('int64')
    x_mask = np.zeros((maxlen_x, n_samples)).astype('float32')
    y_mask = np.zeros((maxlen_y, n_samples)).astype('float32')
    l = np.zeros((n_samples,)).astype('int64')
    for idx, (s_x, s_y, lb) in enumerate(zip(seqs_x, seqs_y, labels)):
        x[:lengths_x[idx], idx] = s_x
        x_mask[:lengths_x[idx], idx] = 1.
        y[:lengths_y[idx], idx] = s_y
        y_mask[:lengths_y[idx], idx] = 1.
        l[idx] = lb

    if torch.cuda.is_available():
        x = Variable(torch.LongTensor(x)).cuda()
        x_mask = Variable(torch.Tensor(x_mask)).cuda()
        y = Variable(torch.LongTensor(y)).cuda()
        y_mask = Variable(torch.Tensor(y_mask)).cuda()
        l = Variable(torch.LongTensor(l)).cuda()
    else:
        x = Variable(torch.LongTensor(x))
        x_mask = Variable(torch.FloatTensor(x_mask))
        y = Variable(torch.LongTensor(y))
        y_mask = Variable(torch.FloatTensor(y_mask))
        l = Variable(torch.LongTensor(l))
    return x, x_mask, y, y_mask, l


def esim_reader(model_path, num_units, num_classes, n_vocab, embedding_size, pretrained_emb, verbose=False):
    model = ESIM(num_units, num_classes, n_vocab,
                 embedding_size, pretrained_emb, verbose)
    if torch.cuda.is_available():
        if verbose:
            print('CUDA is available!')
        model.load_state_dict(torch.load(model_path))
        model.eval()
        model.cuda()
    else:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
    return model


def init_pretrained_embedding(word2id, n_vocab, embedding_dir=None, wv_type=WV_TYPE, unit=300):
    pretrained_emb = norm_weight(n_vocab, unit)
    if embedding_dir is not None:
        wv_dict, wv_arr, wv_size = load_word_vectors(embedding_dir,
                                                    WV_TYPE, unit)
        for word, idx in word2id.items():
            if word in wv_dict:
                pretrained_emb[idx] = wv_arr[wv_dict[word]].numpy()
            else:
                pretrained_emb[idx] = torch.normal(
                    torch.zeros(unit), std=1).numpy()
    return pretrained_emb


def train(indir, vocab_path, embedding_dir, out, num_epochs=500, lr=0.0004, unit=300, batch_size=128, max_length=500, seed=6, verbose=False):
    if seed is not None:
        torch.manual_seed(seed)

    if not os.path.exists(out):
        os.makedirs(out)
    print('Load vocab')
    word2id, n_vocab = load_vocab(vocab_path)

    print('Init pretrained embedding')
    pretrained_emb = init_pretrained_embedding(
        word2id, n_vocab, embedding_dir, WV_TYPE, unit)

    print('Load test data')
    test = TextIterator(os.path.join(indir, 'test', SOURCE_FILENAME),
                        os.path.join(indir, 'test', TARGET_FILENAME),
                        os.path.join(indir, 'test', LABEL_FILENAME),
                        word2id,
                        n_vocab=n_vocab,
                        batch_size=batch_size,
                        shuffle=False)

    print('Load validation data')
    valid = TextIterator(os.path.join(indir, 'dev', SOURCE_FILENAME),
                         os.path.join(indir, 'dev', TARGET_FILENAME),
                         os.path.join(indir, 'dev', LABEL_FILENAME),
                         word2id,
                         n_vocab=n_vocab,
                         batch_size=batch_size,
                         shuffle=False)

    criterion = torch.nn.CrossEntropyLoss()
    model = ESIM(unit, NUM_CLASS, n_vocab, unit, pretrained_emb, verbose)
    if torch.cuda.is_available():
        model = model.cuda()
        criterion = criterion.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    print('start training...')
    accumulated_loss = 0
    batch_counter = 0
    report_interval = 1000
    best_dev_loss = 10e10
    clip_c = 10
    max_len = max_length
    max_result = 0
    model.train()
    for epoch in range(num_epochs):
        print('Epoch: %d' % epoch)
        accumulated_loss = 0
        model.train()
        start_time = time.time()
        train_sents_scaned = 0
        train_num_correct = 0
        batch_counter = 0
        train = TextIterator(os.path.join(indir, 'train', SOURCE_FILENAME),
                             os.path.join(indir, 'train', TARGET_FILENAME),
                             os.path.join(indir, 'train', LABEL_FILENAME),
                             word2id,
                             n_vocab=n_vocab,
                             batch_size=batch_size)
        for x1, x2, y in train:
            x1, x1_mask, x2, x2_mask, y = prepare_data(
                x1, x2, y, maxlen=max_len)
            train_sents_scaned += len(y)
            optimizer.zero_grad()
            output = model(x1, x1_mask, x2, x2_mask)
            result = output.data.cpu().numpy()
            a = np.argmax(result, axis=1)
            b = y.data.cpu().numpy()
            train_num_correct += np.sum(a == b)
            loss = criterion(output, y)
            loss.backward()

            ''''''
            grad_norm = 0.

            for m in list(model.parameters()):
                grad_norm += m.grad.data.norm() ** 2

            for m in list(model.parameters()):
                if grad_norm > clip_c**2:
                    try:
                        m.grad.data = m.grad.data / \
                            torch.sqrt(grad_norm) * clip_c
                    except:
                        pass
            ''''''

            optimizer.step()
            accumulated_loss += loss.data.item()
            batch_counter += 1
            if batch_counter % report_interval == 0:
                msg = '%d completed epochs, %d batches' % (
                    epoch, batch_counter)
                msg += '\t training batch loss: %f' % (
                    accumulated_loss / train_sents_scaned)
                msg += '\t train accuracy: %f' % (
                    train_num_correct / train_sents_scaned)
                print(msg)
        msg = '%d completed epochs, %d batches' % (epoch, batch_counter)
        msg += '\t training batch loss: %f' % (
            accumulated_loss / train_sents_scaned)
        msg += '\t train accuracy: %f' % (train_num_correct /
                                          train_sents_scaned)
        print(msg)
        # valid after each epoch
        model.eval()
        ''''''
        msg = '%d completed epochs, %d batches' % (epoch, batch_counter)
        accumulated_loss = 0
        dev_num_correct = 0
        n_done = 0
        for dev_x1, dev_x2, dev_y in valid:
            n_done += len(dev_x1)
            x1, x1_mask, x2, x2_mask, y = prepare_data(
                dev_x1, dev_x2, dev_y, maxlen=max_len)
            with torch.no_grad():
                output = model(x1, x1_mask, x2, x2_mask)
            result = output.data.cpu().numpy()
            loss = criterion(output, y)
            accumulated_loss += loss.data.item()
            a = np.argmax(result, axis=1)
            b = y.data.cpu().numpy()
            dev_num_correct += np.sum(a == b)
        msg += '\t dev loss: %f' % (accumulated_loss/n_done)
        dev_acc = dev_num_correct / n_done
        msg += '\t dev accuracy: %f' % dev_acc
        print(msg)
        ''''''
        if dev_acc > max_result:
            max_result = dev_acc
            msg = '%d completed epochs, %d batches' % (epoch, batch_counter)
            accumulated_loss = 0
            num_correct = 0
            n_done = 0
            pred = []
            error_analysis = []
            for test_x1, test_x2, test_y in test:
                n_done += len(test_y)
                x1, x1_mask, x2, x2_mask, y = prepare_data(
                    test_x1, test_x2, test_y, maxlen=max_len)
                with torch.no_grad():
                    output = model(x1, x1_mask, x2, x2_mask)
                result = output.data.cpu().numpy()
                loss = criterion(output, y)
                accumulated_loss += loss.data.item()
                a = np.argmax(result, axis=1)
                b = y.data.cpu().numpy()
                num_correct += np.sum(a == b)
                pred.extend(result)
            msg += '\t test loss: %f' % (accumulated_loss / n_done)
            test_acc = num_correct / n_done
            msg += '\t test accuracy: %f' % test_acc
            print(msg)
            torch.save(model.state_dict(), os.path.join(out, 'model_ESIM_snli_visualize.pkl'))
        elapsed_time = time.time() - start_time
        print('Epoch ' + str(epoch) + ' finished within ' +
              str(timedelta(seconds=elapsed_time)))


def evaluate(indir, model_path, vocab_path, embedding_dir, unit=300, batch_size=128, max_length=500, seed=6, verbose=False):
    if seed is not None:
        torch.manual_seed(seed)
    word2id, n_vocab = load_vocab(vocab_path)

    pretrained_emb = init_pretrained_embedding(word2id, n_vocab, embedding_dir,
                                               WV_TYPE, unit)

    data = TextIterator(os.path.join(indir, SOURCE_FILENAME),
                        os.path.join(indir, TARGET_FILENAME),
                        os.path.join(indir, LABEL_FILENAME),
                        word2id,
                        n_vocab=n_vocab,
                        batch_size=batch_size,
                        shuffle=False)

    model = esim_reader(model_path, unit, NUM_CLASS,
                        n_vocab, unit, pretrained_emb, verbose)

    n_done = 0
    n_correct = 0
    pred = []
    for data_x1, data_x2, data_y in tqdm(data):
        n_done += len(data_y)
        x1, x1_mask, x2, x2_mask, y = prepare_data(
            data_x1, data_x2, data_y, maxlen=max_length)
        with torch.no_grad():
            output = model(x1, x1_mask, x2, x2_mask)
        result = output.data.cpu().numpy()
        a = np.argmax(result, axis=1)
        b = y.data.cpu().numpy()
        n_correct += np.sum(a == b)
        pred.extend(result)

    test_acc = n_correct / n_done
    print('Accuracy: %f' % test_acc)

from ..utils import *
from ..common.defs import *
from ..common.random_seed import set_random_seed
import argparse
import autograd.numpy as np
from autograd import grad
import random
from tqdm import tqdm


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--indir', type=str,
                        default='data/', help='Input directory')
    parser.add_argument('-o', '--out', type=str,
                        default='dist/mter_result', help='Ouput directory')
    parser.add_argument('-e', '--epoch', type=int, default=100000,
                        help='Max number of sweeps over the dataset to train')
    parser.add_argument('-rs', '--random_seed', type=int,
                        default=None, help='Random seed value')
    return parser.parse_args()


cases = {
    1: {'HA': 'Ma, Nb -> MNab', 'HAT': 'MNab, Oab -> MNO', 'HA_sub': 'a, b -> ab', 'HAT_sub': 'ab, ab -> ', 'HAT_fea': 'ab,Oab -> O'},
    2: {'HA': 'Ma, Nab -> MNb', 'HAT': 'MNb, Ob -> MNO', 'HA_sub': 'a, ab -> b', 'HAT_sub': 'b, b -> ', 'HAT_fea': 'b,Ob -> O'},
    3: {'HA': 'Mab, Na -> MNb', 'HAT': 'MNb, Ob -> MNO', 'HA_sub': 'ab, a -> b', 'HAT_sub': 'b, b -> ', 'HAT_fea': 'b,Ob -> O'},
    4: {'HA': 'Ma, Na -> MNa', 'HAT': 'MNa, Oa -> MNO', 'HA_sub': 'a, a -> a', 'HAT_sub': 'a, a -> ', 'HAT_fea': 'a,Oa -> O'},
    5: {'H': 'abc, Ma -> Mbc', 'HA': 'Mbc, Nb -> MNc', 'HAT': 'MNc, Oc -> MNO', 'H_sub': 'abc, a -> bc', 'HA_sub': 'bc, b -> c', 'HAT_sub': 'c, c -> ', 'HA_fea': 'bc, b -> c', 'HAT_fea': 'c,Oc -> O'}
}


def multi_sps_case(G, H, A, T, case, index):
    tensor_value1 = np.einsum(cases[case]['H_sub'], G, H[index[0]])
    tensor_value2 = np.einsum(
        cases[case]['HA_sub'], tensor_value1, A[index[1]])
    return np.einsum(cases[case]['HAT_sub'], tensor_value2, T[index[2]])


def multi_sps_feature_case(G, H, A, T, case, index):
    tensor_value1 = np.einsum(cases[case]['H_sub'], G, H[index[0]])
    tensor_value2 = np.einsum(
        cases[case]['HA_fea'], tensor_value1, A[index[1]])
    return np.einsum(cases[case]['HAT_fea'], tensor_value2, T)


def cost_abs_sparse_BPR_SGD(G1, G2, G3, U0, U1, U2, I0, I1, I2, F0, F1, F2, F3, W0, W1, W2,
                            sps_tensor_useritemf, sps_tensor_userwordf, sps_tensor_itemwordf, overall_rating_matrix,
                            I_num, F_num, U0_dim, U1_dim, U2_dim, I0_dim, I1_dim, I2_dim, F0_dim, F1_dim, F2_dim, F3_dim, W0_dim, W1_dim, W2_dim,
                            lmd_BPR, case):

    element_list_useritemf = list(sps_tensor_useritemf)
    element_list_userwordf = list(sps_tensor_userwordf)
    element_list_itemwordf = list(sps_tensor_itemwordf)
    error_square1 = 0
    error_square2 = 0
    error_square3 = 0
    error_BPR = 0
    element_max_iter = 300
    BPR_pair_num = 100
    lmd_reg = 0.05

    # loss of item/feature recommendation task
    for kkk in range(element_max_iter):
        [key] = random.sample(element_list_useritemf, 1)
        index = get_index(key)
        tensor_value1 = np.einsum(cases[case]['H_sub'], G1[0:U0_dim], U0[index[0]]) + np.einsum(
            cases[case]['H_sub'], G1[U0_dim:(U0_dim+U1_dim)], U1[index[0]])
        tensor_value2 = np.einsum(cases[case]['HA_sub'], tensor_value1[0:I0_dim], I0[index[1]]) + np.einsum(
            cases[case]['HA_sub'], tensor_value1[I0_dim:(I0_dim+I1_dim)], I1[index[1]])
        tensor_value = np.einsum(cases[case]['HAT_sub'], tensor_value2[0:F0_dim], F0[index[2]]) + np.einsum(
            cases[case]['HAT_sub'], tensor_value2[F0_dim:(F0_dim+F1_dim)], F1[index[2]])
        error_square1 += (tensor_value - sps_tensor_useritemf[key])**2
    error_square1 = error_square1/element_max_iter

    for sss in range(BPR_pair_num):
        [key] = random.sample(element_list_useritemf, 1)
        index = get_index(key)
        user = int(index[0])
        user_item_vector = overall_rating_matrix[user, :]
        item_i = int(index[1])
        item_j = int(I_num*random.random())

        if user_item_vector[item_i] < user_item_vector[item_j]:
            tmp = item_i
            item_i = item_j
            item_j = tmp
        if user_item_vector[item_i] == user_item_vector[item_j]:
            current_error2 = 0
        else:
            '''
            U = np.append(U0[user],U1[user])
            I_i = np.append(I0[item_i],I1[item_i])
            I_j = np.append(I0[item_j],I1[item_j])
            '''
            tensor_value1 = np.einsum(cases[case]['H_sub'], G1[0:U0_dim], U0[user]) + np.einsum(
                cases[case]['H_sub'], G1[U0_dim:(U0_dim+U1_dim)], U1[user])
            tensor_value2 = np.einsum(cases[case]['HA_sub'], tensor_value1[0:I0_dim], I0[item_i]-I0[item_j]) + np.einsum(
                cases[case]['HA_sub'], tensor_value1[I0_dim:(I0_dim+I1_dim)], I1[item_i]-I1[item_j])
            over_diff = np.einsum(cases[case]['HAT_sub'], tensor_value2[0:F0_dim], F0[F_num]) + np.einsum(
                cases[case]['HAT_sub'], tensor_value2[F0_dim:(F0_dim+F1_dim)], F1[F_num])
            current_error2 = np.log(1/(1+np.exp(0 - over_diff)))
        error_BPR += current_error2
    error_BPR = error_BPR/BPR_pair_num

    # loss of word recommendation task
    for kkk in range(element_max_iter):
        [key] = random.sample(element_list_userwordf, 1)
        index = get_index(key)
        tensor_value1 = np.einsum(cases[case]['H_sub'], G2[0:U0_dim], U0[index[0]]) + np.einsum(
            cases[case]['H_sub'], G2[U0_dim:(U0_dim+U2_dim)], U2[index[0]])
        tensor_value2 = np.einsum(cases[case]['HA_sub'], tensor_value1[0:F0_dim], F0[index[1]]) + np.einsum(
            cases[case]['HA_sub'], tensor_value1[F0_dim:(F0_dim+F2_dim)], F2[index[1]])
        tensor_value = np.einsum(cases[case]['HAT_sub'], tensor_value2[0:W0_dim], W0[index[2]]) + np.einsum(
            cases[case]['HAT_sub'], tensor_value2[W0_dim:(W0_dim+W1_dim)], W1[index[2]])
        error_square2 += (tensor_value - sps_tensor_userwordf[key])**2
    error_square2 = error_square2/element_max_iter

    for kkk in range(element_max_iter):
        [key] = random.sample(element_list_itemwordf, 1)
        index = get_index(key)
        tensor_value1 = np.einsum(cases[case]['H_sub'], G3[0:I0_dim], I0[index[0]]) + np.einsum(
            cases[case]['H_sub'], G3[I0_dim:(I0_dim+I2_dim)], I2[index[0]])
        tensor_value2 = np.einsum(cases[case]['HA_sub'], tensor_value1[0:F0_dim], F0[index[1]]) + np.einsum(
            cases[case]['HA_sub'], tensor_value1[F0_dim:(F0_dim+F3_dim)], F3[index[1]])
        tensor_value = np.einsum(cases[case]['HAT_sub'], tensor_value2[0:W0_dim], W0[index[2]]) + np.einsum(
            cases[case]['HAT_sub'], tensor_value2[W0_dim:(W0_dim+W2_dim)], W2[index[2]])
        error_square3 += (tensor_value - sps_tensor_itemwordf[key])**2
    error_square3 = error_square3/element_max_iter

    error_reg = 0

    error = G1.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    error = G2.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    error = G3.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    error = U0.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    #error = U1.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    #error = U2.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    error = I0.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    #error = I1.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    #error = I2.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    error = F0.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    #error = F1.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    #error = F2.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    #error = F3.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    error = W0.flatten()
    error_reg += np.sqrt((error ** 2).mean())
    #error = W1.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    #error = W2.flatten()
    #error_reg += np.sqrt((error ** 2).mean())
    # return error1

    print('Least square1:', error_square1)
    print('Least square2:', error_square2)
    print('Least square3:', error_square3)
    print('BPR:', error_BPR)
    print('Total lost:', error_square1 + error_square2 +
          error_square3 - lmd_BPR*error_BPR)
    return error_square1 + error_square2 + error_square3 - lmd_BPR*error_BPR + lmd_reg*error_reg


class MTER():

    def __init__(self, n_user, n_item, n_aspect, n_opinion, U0_dim=15, U1_dim=0, U2_dim=0, I0_dim=15, I1_dim=0, I2_dim=0, F0_dim=10, F1_dim=0, F2_dim=0, F3_dim=0, W0_dim=12, W1_dim=0, W2_dim=0, lambdaBPR=100, case=5, random_seed=0, eps=1e-8):  # init params for model
        # G1,G2,G3,U0,U1,U2,I0,I1,I2,F0,F1,F2,F3,W0,W1,W2
        self.U0_dim, self.U1_dim, self.U2_dim, self.I0_dim, self.I1_dim, self.I2_dim, self.F0_dim, self.F1_dim, self.F2_dim, self.F3_dim, self.W0_dim, self.W1_dim, self.W2_dim, self.lambdaBPR, self.case = U0_dim, U1_dim, U2_dim, I0_dim, I1_dim, I2_dim, F0_dim, F1_dim, F2_dim, F3_dim, W0_dim, W1_dim, W2_dim, lambdaBPR, case
        self.eps = eps
        self.G1 = None
        self.G2 = None
        self.G3 = None
        self.U0 = None
        self.U1 = None
        self.U2 = None
        self.I0 = None
        self.I1 = None
        self.I2 = None
        self.F0 = None
        self.F1 = None
        self.F2 = None
        self.F3 = None
        self.W0 = None
        self.W1 = None
        self.W2 = None
        self.U_num = n_user
        self.I_num = n_item
        self.F_num = n_aspect
        self.F_num_1more = self.F_num + 1
        self.W_num = n_opinion
        self.reset_all()

    def reset_all(self):
        G1_dim_initial = (self.U0_dim+self.U1_dim, self.I0_dim +
                          self.I1_dim, self.F0_dim+self.F1_dim)
        G2_dim_initial = (self.U0_dim+self.U2_dim, self.F0_dim +
                          self.F2_dim, self.W0_dim+self.W1_dim)
        G3_dim_initial = (self.I0_dim+self.I2_dim, self.F0_dim +
                          self.F3_dim, self.W0_dim+self.W2_dim)
        U0_dim_initial = (self.U_num, self.U0_dim)
        U1_dim_initial = (self.U_num, self.U1_dim)
        U2_dim_initial = (self.U_num, self.U2_dim)
        I0_dim_initial = (self.I_num, self.I0_dim)
        I1_dim_initial = (self.I_num, self.I1_dim)
        I2_dim_initial = (self.I_num, self.I2_dim)
        F0_dim_initial = (self.F_num_1more, self.F0_dim)
        F1_dim_initial = (self.F_num_1more, self.F1_dim)
        F2_dim_initial = (self.F_num_1more, self.F2_dim)
        F3_dim_initial = (self.F_num_1more, self.F3_dim)
        W0_dim_initial = (self.W_num, self.W0_dim)
        W1_dim_initial = (self.W_num, self.W1_dim)
        W2_dim_initial = (self.W_num, self.W2_dim)
        self.G1 = np.random.rand(*G1_dim_initial)
        self.G2 = np.random.rand(*G2_dim_initial)
        self.G3 = np.random.rand(*G3_dim_initial)
        self.U0 = np.random.rand(*U0_dim_initial)
        self.U1 = np.random.rand(*U1_dim_initial)
        self.U2 = np.random.rand(*U2_dim_initial)
        self.I0 = np.random.rand(*I0_dim_initial)
        self.I1 = np.random.rand(*I1_dim_initial)
        self.I2 = np.random.rand(*I2_dim_initial)
        self.F0 = np.random.rand(*F0_dim_initial)
        self.F1 = np.random.rand(*F1_dim_initial)
        self.F2 = np.random.rand(*F2_dim_initial)
        self.F3 = np.random.rand(*F3_dim_initial)
        self.W0 = np.random.rand(*W0_dim_initial)
        self.W1 = np.random.rand(*W1_dim_initial)
        self.W2 = np.random.rand(*W2_dim_initial)

    def train(self, train_data, max_iter=100000, lr=0.1):  # train model
        sum_square_gradients_G1 = np.zeros_like(self.G1)
        sum_square_gradients_G2 = np.zeros_like(self.G2)
        sum_square_gradients_G3 = np.zeros_like(self.G3)
        sum_square_gradients_U0 = np.zeros_like(self.U0)
        sum_square_gradients_U1 = np.zeros_like(self.U1)
        sum_square_gradients_U2 = np.zeros_like(self.U2)
        sum_square_gradients_I0 = np.zeros_like(self.I0)
        sum_square_gradients_I1 = np.zeros_like(self.I1)
        sum_square_gradients_I2 = np.zeros_like(self.I2)
        sum_square_gradients_F0 = np.zeros_like(self.F0)
        sum_square_gradients_F1 = np.zeros_like(self.F1)
        sum_square_gradients_F2 = np.zeros_like(self.F2)
        sum_square_gradients_F3 = np.zeros_like(self.F3)
        sum_square_gradients_W0 = np.zeros_like(self.W0)
        sum_square_gradients_W1 = np.zeros_like(self.W1)
        sum_square_gradients_W2 = np.zeros_like(self.W2)
        cost = cost_abs_sparse_BPR_SGD

        mg = grad(cost, argnum=[0, 1, 2, 3, 4, 5, 6,
                                7, 8, 9, 10, 11, 12, 13, 14, 15])

        for _ in tqdm(range(max_iter), 'Training'):
            del_g1, del_g2, del_g3, del_u0, del_u1, del_u2, del_i0, del_i1, del_i2, del_f0, del_f1, del_f2, del_f3, del_w0, del_w1, del_w2 = mg(self.G1, self.G2, self.G3, self.U0, self.U1, self.U2, self.I0, self.I1, self.I2, self.F0, self.F1, self.F2, self.F3, self.W0, self.W1, self.W2,
                                                                                                                                                train_data['uif'], train_data['ufo'], train_data[
                                                                                                                                                    'ifo'], train_data['rating'], self.I_num, self.F_num,
                                                                                                                                                self.U0_dim, self.U1_dim, self.U2_dim, self.I0_dim, self.I1_dim, self.I2_dim, self.F0_dim, self.F1_dim, self.F2_dim, self.F3_dim, self.W0_dim, self.W1_dim, self.W2_dim, self.lambdaBPR, self.case)

            sum_square_gradients_G1 += self.eps + np.square(del_g1)
            sum_square_gradients_G2 += self.eps + np.square(del_g2)
            sum_square_gradients_G3 += self.eps + np.square(del_g3)
            sum_square_gradients_U0 += self.eps + np.square(del_u0)
            sum_square_gradients_U1 += self.eps + np.square(del_u1)
            sum_square_gradients_U2 += self.eps + np.square(del_u2)
            sum_square_gradients_I0 += self.eps + np.square(del_i0)
            sum_square_gradients_I1 += self.eps + np.square(del_i1)
            sum_square_gradients_I2 += self.eps + np.square(del_i2)
            sum_square_gradients_F0 += self.eps + np.square(del_f0)
            sum_square_gradients_F1 += self.eps + np.square(del_f1)
            sum_square_gradients_F2 += self.eps + np.square(del_f2)
            sum_square_gradients_F3 += self.eps + np.square(del_f3)
            sum_square_gradients_W0 += self.eps + np.square(del_w0)
            sum_square_gradients_W1 += self.eps + np.square(del_w1)
            sum_square_gradients_W2 += self.eps + np.square(del_w2)

            lr_g1 = np.divide(lr, np.sqrt(sum_square_gradients_G1))
            lr_g2 = np.divide(lr, np.sqrt(sum_square_gradients_G2))
            lr_g3 = np.divide(lr, np.sqrt(sum_square_gradients_G3))
            lr_u0 = np.divide(lr, np.sqrt(sum_square_gradients_U0))
            lr_u1 = np.divide(lr, np.sqrt(sum_square_gradients_U1))
            lr_u2 = np.divide(lr, np.sqrt(sum_square_gradients_U2))
            lr_i0 = np.divide(lr, np.sqrt(sum_square_gradients_I0))
            lr_i1 = np.divide(lr, np.sqrt(sum_square_gradients_I1))
            lr_i2 = np.divide(lr, np.sqrt(sum_square_gradients_I2))
            lr_f0 = np.divide(lr, np.sqrt(sum_square_gradients_F0))
            lr_f1 = np.divide(lr, np.sqrt(sum_square_gradients_F1))
            lr_f2 = np.divide(lr, np.sqrt(sum_square_gradients_F2))
            lr_f3 = np.divide(lr, np.sqrt(sum_square_gradients_F3))
            lr_w0 = np.divide(lr, np.sqrt(sum_square_gradients_W0))
            lr_w1 = np.divide(lr, np.sqrt(sum_square_gradients_W1))
            lr_w2 = np.divide(lr, np.sqrt(sum_square_gradients_W2))

            self.G1 -= lr_g1 * del_g1
            self.G2 -= lr_g2 * del_g2
            self.G3 -= lr_g3 * del_g3
            self.U0 -= lr_u0 * del_u0
            self.U1 -= lr_u1 * del_u1
            self.U2 -= lr_u2 * del_u2
            self.I0 -= lr_i0 * del_i0
            self.I1 -= lr_i1 * del_i1
            self.I2 -= lr_i2 * del_i2
            self.F0 -= lr_f0 * del_f0
            self.F1 -= lr_f1 * del_f1
            self.F2 -= lr_f2 * del_f2
            self.F3 -= lr_f3 * del_f3
            self.W0 -= lr_w0 * del_w0
            self.W1 -= lr_w1 * del_w1
            self.W2 -= lr_w2 * del_w2

            self.G1[self.G1 < 0] = 0
            self.G2[self.G2 < 0] = 0
            self.G3[self.G3 < 0] = 0
            self.U0[self.U0 < 0] = 0
            self.U1[self.U1 < 0] = 0
            self.U2[self.U2 < 0] = 0
            self.I0[self.I0 < 0] = 0
            self.I1[self.I1 < 0] = 0
            self.I2[self.I2 < 0] = 0
            self.F0[self.F0 < 0] = 0
            self.F1[self.F1 < 0] = 0
            self.F2[self.F2 < 0] = 0
            self.F3[self.F3 < 0] = 0
            self.W0[self.W0 < 0] = 0
            self.W1[self.W1 < 0] = 0
            self.W2[self.W2 < 0] = 0
        print('Done training')
        return self.G1, self.G2, self.G3, self.U0, self.U1, self.U2, self.I0, self.I1, self.I2, self.F0, self.F1, self.F2, self.F3, self.W0, self.W1, self.W2


class MTERReader():
    def __init__(self, input_path='./data/mter_result', case=5, verbose=False):
        self.user2index = load_dict(
            os.path.join(input_path, USER_DICT_FILENAME))
        self.item2index = load_dict(
            os.path.join(input_path, ITEM_DICT_FILENAME))
        self.aspect2index = load_dict(
            os.path.join(input_path, ASPECT_DICT_FILENAME))
        self.index2aspect = {v: k for k, v in self.aspect2index.items()}
        self.opinion2index = load_dict(
            os.path.join(input_path, OPINION_DICT_FILENAME))
        self.index2opinion = {v: k for k, v in self.opinion2index.items()}
        self.aspect_opinions = load_json(
            os.path.join(input_path, ASPECT_OPINION_FILENAME))
        self.F_num = max(self.aspect2index.values()) + 1
        self.G1 = load_dense_tensor(os.path.join(input_path, 'G1'))
        self.G2 = load_dense_tensor(os.path.join(input_path, 'G2'))
        self.G3 = load_dense_tensor(os.path.join(input_path, 'G3'))
        self.U0 = load_dense_matrix(os.path.join(input_path, 'U0'))
        self.U1 = load_dense_matrix(os.path.join(input_path, 'U1'))
        self.U2 = load_dense_matrix(os.path.join(input_path, 'U2'))
        self.I0 = load_dense_matrix(os.path.join(input_path, 'I0'))
        self.I1 = load_dense_matrix(os.path.join(input_path, 'I1'))
        self.I2 = load_dense_matrix(os.path.join(input_path, 'I2'))
        self.F0 = load_dense_matrix(os.path.join(input_path, 'F0'))
        self.F1 = load_dense_matrix(os.path.join(input_path, 'F1'))
        self.F2 = load_dense_matrix(os.path.join(input_path, 'F2'))
        self.F3 = load_dense_matrix(os.path.join(input_path, 'F3'))
        self.W0 = load_dense_matrix(os.path.join(input_path, 'W0'))
        self.W1 = load_dense_matrix(os.path.join(input_path, 'W1'))
        self.W2 = load_dense_matrix(os.path.join(input_path, 'W2'))
        self.case = case
        self.U_task1 = np.concatenate((self.U0, self.U1), axis=1)
        self.U_task2 = np.concatenate((self.U0, self.U2), axis=1)
        self.I_task1 = np.concatenate((self.I0, self.I1), axis=1)
        self.I_task2 = np.concatenate((self.I0, self.I2), axis=1)
        self.F_task1 = np.concatenate((self.F0, self.F1), axis=1)
        self.F_task2_u = np.concatenate((self.F0, self.F2), axis=1)
        self.F_task2_i = np.concatenate((self.F0, self.F3), axis=1)
        self.W_task2_u = np.concatenate((self.W0, self.W1), axis=1)
        self.W_task2_i = np.concatenate((self.W0, self.W2), axis=1)
        self.verbose = verbose
        if self.verbose:
            print('Load MTER from %s' % input_path)

    def get_aspect_vector(self, raw_uid, raw_iid):
        user_id = self.user2index.get(raw_uid)
        item_id = self.item2index.get(raw_iid)
        return multi_sps_feature_case(self.G1, self.U_task1, self.I_task1, self.F_task1, self.case, [user_id, item_id])[:-1]

    def get_aspect_score(self, raw_uid, raw_iid, aspect):
        aspect_id = self.aspect2index.get(aspect)
        aspect_v = self.get_aspect_vector(raw_uid, raw_iid)
        return aspect_v[aspect_id]

    def get_top_k_aspects(self, raw_uid, raw_iid, candidates, top_k=3):
        candidates = [w for w in candidates if w in self.aspect2index]
        candidate_ids = [self.aspect2index[w] for w in candidates]
        aspect_vector = self.get_aspect_vector(raw_uid, raw_iid)[candidate_ids]
        return [candidates[i] for i in aspect_vector.argsort()[-top_k:][::-1]]

    def get_opinion_vector(self, raw_uid, raw_iid, aspect):
        userId = self.user2index.get(raw_uid)
        itemId = self.item2index.get(raw_iid)
        aspectId = self.aspect2index.get(aspect)
        user_opinion_vector = multi_sps_feature_case(
            self.G2, self.U_task2, self.F_task2_u[0:self.F_num], self.W_task2_u, self.case, [userId, aspectId])
        item_opinion_vector = multi_sps_feature_case(
            self.G3, self.I_task2, self.F_task2_i[0:self.F_num], self.W_task2_i, self.case, [itemId, aspectId])
        return user_opinion_vector * item_opinion_vector

    def get_top_k_opinions(self, raw_uid, raw_iid, aspect, candidates, top_k=3):
        candidates = [w for w in candidates if w in self.opinion2index]
        candidate_ids = [self.opinion2index[w] for w in candidates]
        opinion_vector = self.get_opinion_vector(raw_uid, raw_iid, aspect)
        opinion_vector = opinion_vector[candidate_ids]
        return [candidates[i] for i in opinion_vector.argsort()[-top_k:][::-1]]


def get_dataset(path, n_user, n_item, n_aspect, n_opinion, N=5):
    train_uif_file = os.path.join(path, UIF_TRAIN_FILENAME)
    train_uifo_file = os.path.join(path, UIFO_TRAIN_FILENAME)
    test_uif_file = os.path.join(path, UIF_TEST_FILENAME)
    test_uifo_file = os.path.join(path, UIFO_TEST_FILENAME)
    train = get_data(train_uif_file, train_uifo_file,
                     n_user, n_item, n_aspect, n_opinion, N)
    test = get_data(test_uif_file, test_uifo_file, n_user,
                    n_item, n_aspect, n_opinion, N)
    return train, test


def get_data(uif_file, uifo_file, n_user, n_item, n_aspect, n_opinion, N=5):
    data = {}
    data['uif'], data['rating'] = get_uif_data(
        uif_file, n_user, n_item, n_aspect, N)
    data['ufo'], data['ifo'] = get_uifo_data(
        uifo_file, n_user, n_item, n_aspect, n_opinion, N)
    return data


def get_index(key):
    index = key[1:-1].split(',')
    for i in range(len(index)):
        index[i] = int(index[i])
    return index


def get_uif_data(path, n_user, n_item, n_aspect, N):
    uif = {}
    overall_ratings = np.zeros((n_user, n_item))
    with open(path, 'r') as f:
        for line in f:
            data_line = line.strip().split(',')
            u_id = int(data_line[0])
            i_id = int(data_line[1])
            overall_rating = float(data_line[2])
            overall_ratings[u_id, i_id] = overall_rating
            uif[str([u_id, i_id, n_aspect])] = overall_rating
            aspect_sentiments = data_line[3].strip().split()
            for pair in aspect_sentiments:
                aspect, sentiment = pair.split(':')
                aspect = int(aspect)
                sentiment = int(sentiment)
                key = str([u_id, i_id, aspect])
                if key not in uif:
                    uif[key] = 0
                uif[key] += sentiment
    for key, sentiment in uif.items():
        index = get_index(key)
        if index[2] != n_aspect:
            uif[key] = sentiment_score(sentiment, N)
    return uif, overall_ratings


def get_uifo_data(path, n_user, n_item, n_aspect, n_opinion, N):
    ufo = {}
    ifo = {}
    with open(path, 'r') as f:
        for line in f:
            data_line = line.strip().split(',')
            u_id = int(data_line[0])
            i_id = int(data_line[1])
            a_id = int(data_line[2])
            o_id = int(data_line[3])
            count = int(data_line[4])
            u_key = str([u_id, a_id, o_id])
            i_key = str([i_id, a_id, o_id])
            if u_key not in ufo:
                ufo[u_key] = 0
            if i_key not in ifo:
                ifo[i_key] = 0
            ufo[u_key] += count
            ifo[i_key] += count
    for key, count in ufo.items():
        ufo[key] = frequent_score(count, N)
    for key, count in ifo.items():
        ifo[key] = frequent_score(count, N)
    return ufo, ifo


def main(args):
    if not os.path.exists(args.out):
        os.makedirs(args.out)
    if args.random_seed:
        set_random_seed(args.random_seed)
    max_iter = args.epoch
    user2index = load_dict(os.path.join(args.indir, USER_DICT_FILENAME))
    item2index = load_dict(os.path.join(args.indir, ITEM_DICT_FILENAME))
    aspect2index = load_dict(os.path.join(args.indir, ASPECT_DICT_FILENAME))
    opinion2index = load_dict(os.path.join(args.indir, OPINION_DICT_FILENAME))
    n_user = max(user2index.values()) + 1
    n_item = max(item2index.values()) + 1
    n_aspect = max(aspect2index.values()) + 1
    n_opinion = max(opinion2index.values()) + 1
    train, test = get_dataset(args.indir, n_user, n_item, n_aspect, n_opinion)
    mter = MTER(n_user, n_item, n_aspect, n_opinion)
    [G1, G2, G3, U0, U1, U2, I0, I1, I2, F0, F1, F2, F3, W0,
        W1, W2] = mter.train(train, max_iter=max_iter, lr=0.1)
    print('Export all weights')
    export_dense_tensor(G1, os.path.join(args.out, 'G1'))
    export_dense_tensor(G2, os.path.join(args.out, 'G2'))
    export_dense_tensor(G3, os.path.join(args.out, 'G3'))
    export_dense_matrix(U0, os.path.join(args.out, 'U0'))
    export_dense_matrix(U1, os.path.join(args.out, 'U1'))
    export_dense_matrix(U2, os.path.join(args.out, 'U2'))
    export_dense_matrix(I0, os.path.join(args.out, 'I0'))
    export_dense_matrix(I1, os.path.join(args.out, 'I1'))
    export_dense_matrix(I2, os.path.join(args.out, 'I2'))
    export_dense_matrix(F0, os.path.join(args.out, 'F0'))
    export_dense_matrix(F1, os.path.join(args.out, 'F1'))
    export_dense_matrix(F2, os.path.join(args.out, 'F2'))
    export_dense_matrix(F3, os.path.join(args.out, 'F3'))
    export_dense_matrix(W0, os.path.join(args.out, 'W0'))
    export_dense_matrix(W1, os.path.join(args.out, 'W1'))
    export_dense_matrix(W2, os.path.join(args.out, 'W2'))
    print('Export dictionary')
    save_dict(user2index, os.path.join(args.out, USER_DICT_FILENAME))
    save_dict(item2index, os.path.join(args.out, ITEM_DICT_FILENAME))
    save_dict(aspect2index, os.path.join(args.out, ASPECT_DICT_FILENAME))
    save_dict(opinion2index, os.path.join(args.out, OPINION_DICT_FILENAME))
    print('Done!')


if __name__ == '__main__':
    main(parse_arguments())

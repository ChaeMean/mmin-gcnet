import os
import json
import random
import torch
import numpy as np
import h5py
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence

from data.base_dataset import BaseDataset

from collections import defaultdict




class MultimodalMissDataset(BaseDataset):
    @staticmethod
    def modify_commandline_options(parser, isTrain=None):
        parser.add_argument('--cvNo', type=int, help='which cross validation set')
        parser.add_argument('--A_type', type=str, help='which audio feat to use')
        parser.add_argument('--V_type', type=str, help='which visual feat to use')
        parser.add_argument('--L_type', type=str, help='which lexical feat to use')
        parser.add_argument('--output_dim', type=int, help='how many label types in this dataset')
        parser.add_argument('--norm_method', type=str, choices=['utt', 'trn'],
                            help='how to normalize input comparE feature')
        parser.add_argument('--corpus_name', type=str, default='MOSI', help='which dataset to use')
        return parser

    def __init__(self, opt, set_name):
        ''' IEMOCAP dataset reader
            set_name in ['trn', 'val', 'tst']
        '''
        super().__init__(opt)

        # record & load basic settings
        cvNo = opt.cvNo
        self.set_name = set_name
        pwd = os.path.abspath(__file__)
        pwd = os.path.dirname(pwd)
        config = json.load(open(os.path.join(pwd, 'config', f'{opt.corpus_name}_config.json')))
        self.norm_method = opt.norm_method
        self.corpus_name = opt.corpus_name
        # load feature
        self.A_type = opt.A_type
        self.all_A = \
            h5py.File(os.path.join(config['feature_root'], 'A', f'{self.A_type}.h5'), 'r')
        if self.A_type == 'covarep':
            self.mean_std = h5py.File(os.path.join(config['feature_root'], 'A', 'covarep_mean_std.h5'), 'r')
            self.mean = torch.from_numpy(self.mean_std[str(cvNo)]['mean'][()]).unsqueeze(0).float()
            self.std = torch.from_numpy(self.mean_std[str(cvNo)]['std'][()]).unsqueeze(0).float()
        elif self.A_type == 'covarep_raw':
            self.mean, self.std = self.calc_mean_std()

        self.V_type = opt.V_type
        self.all_V = \
            h5py.File(os.path.join(config['feature_root'], 'V', f'{self.V_type}.h5'), 'r')
        self.L_type = opt.L_type
        self.all_L = \
            h5py.File(os.path.join(config['feature_root'], 'L', f'{self.L_type}.h5'), 'r')

        # load dataset in memory
        if opt.in_mem:
            self.all_A = self.h5_to_dict(self.all_A)
            self.all_V = self.h5_to_dict(self.all_V)
            self.all_L = self.h5_to_dict(self.all_L)

        # load target
        label_path = os.path.join(config['target_root'], f'{cvNo}', f"{set_name}_label.npy")
        int2name_path = os.path.join(config['target_root'], f'{cvNo}', f"{set_name}_int2name.npy")
        self.label = np.load(label_path)
        if self.corpus_name == 'MOSI':
            # self.label = np.argmax(self.label, axis=1)
            self.label = np.load(label_path)
        self.int2name = np.load(int2name_path)
        # make missing index
        if set_name != 'trn':  # val && tst
            self.missing_index = torch.tensor([
                                                  [1, 0, 0],  # AZZ
                                                  [0, 1, 0],  # ZVZ
                                                  [0, 0, 1],  # ZZL
                                                  [1, 1, 0],  # AVZ
                                                  [1, 0, 1],  # AZL
                                                  [0, 1, 1],  # ZVL
                                                  [1, 1, 1],  # AVL
                                              ] * len(self.label)).long()
            self.miss_type = ['azz', 'zvz', 'zzl', 'avz', 'azl', 'zvl', 'avl'] * len(self.label)
        else:  # trn
            self.missing_index = [
                [1, 0, 0],  # AZZ
                [0, 1, 0],  # ZVZ
                [0, 0, 1],  # ZZL
                [1, 1, 0],  # AVZ
                [1, 0, 1],  # AZL
                [0, 1, 1],  # ZVL
                [1, 1, 1],  # AVL
            ]
            self.miss_type = ['azz', 'zvz', 'zzl', 'avz', 'azl', 'zvl', 'avl']

        # set collate function
        self.manual_collate_fn = True

    def h5_to_dict(self, h5f):
        ret = {}
        for key in h5f.keys():
            ret[key] = h5f[key][()]
        return ret

    def __getitem__(self, index):
        if self.set_name != 'trn':
            feat_idx = index // 7  # totally 6 missing types
            missing_index = self.missing_index[index]
            miss_type = self.miss_type[index]
        else:
            feat_idx = index
            _miss_i = random.choice(list(range(len(self.missing_index))))
            missing_index = torch.tensor(self.missing_index[_miss_i]).long()
            miss_type = self.miss_type[_miss_i]

        int2name = self.int2name[feat_idx]
        if self.corpus_name == 'MOSI':
            # if int2name_item is numpy array -> [0]
            if isinstance(int2name, np.ndarray):
                val = int2name[0]
            else:
                val = int2name
            # if val is bytes type -> decode
            if isinstance(val, bytes):
                val = val.decode("utf-8")
            int2name = val
        label = torch.tensor(self.label[feat_idx])

        # process A_feat
        A_feat = torch.from_numpy(self.all_A[int2name][()]).float()
        if self.A_type == 'covarep' or self.A_type == 'covarep_raw':
            A_feat = self.normalize_on_utt(A_feat) if self.norm_method == 'utt' else self.normalize_on_trn(A_feat)
        # process V_feat
        V_feat = torch.from_numpy(self.all_V[int2name][()]).float()
        # proveee L_feat
        L_feat = torch.from_numpy(self.all_L[int2name][()]).float()

        return {
            'A_feat': A_feat,
            'V_feat': V_feat,
            'L_feat': L_feat,
            'label': label,
            'int2name': int2name,
            'missing_index': missing_index,
            'miss_type': miss_type
        } if self.set_name == 'trn' else {
            'A_feat': A_feat * missing_index[0],
            'V_feat': V_feat * missing_index[1],
            'L_feat': L_feat * missing_index[2],
            'label': label,
            'int2name': int2name,
            'missing_index': missing_index,
            'miss_type': miss_type
        }

    def __len__(self):
        return len(self.missing_index) if self.set_name != 'trn' else len(self.label)

    def normalize_on_utt(self, features):
        mean_f = torch.mean(features, dim=0).unsqueeze(0).float()
        std_f = torch.std(features, dim=0).unsqueeze(0).float()
        std_f[std_f == 0.0] = 1.0
        features = (features - mean_f) / std_f
        return features

    def normalize_on_trn(self, features):
        features = (features - self.mean) / self.std
        return features

    def calc_mean_std(self):
        utt_ids = [utt_id for utt_id in self.all_A.keys()]
        feats = np.array([self.all_A[utt_id] for utt_id in utt_ids])
        _feats = feats.reshape(-1, feats.shape[2])
        mean = np.mean(_feats, axis=0)
        std = np.std(_feats, axis=0)
        std[std == 0.0] = 1.0
        return mean, std

    def collate_fn(self, batch):
        A = [sample['A_feat'] for sample in batch]
        V = [sample['V_feat'] for sample in batch]
        L = [sample['L_feat'] for sample in batch]
        lengths = torch.tensor([len(sample) for sample in A]).long()
        A = pad_sequence(A, batch_first=True, padding_value=0)
        V = pad_sequence(V, batch_first=True, padding_value=0)
        L = pad_sequence(L, batch_first=True, padding_value=0)
        label = torch.tensor([sample['label'] for sample in batch])
        int2name = [sample['int2name'] for sample in batch]
        missing_index = torch.cat([sample['missing_index'].unsqueeze(0) for sample in batch], axis=0)
        miss_type = [sample['miss_type'] for sample in batch]
        return {
            'A_feat': A,
            'V_feat': V,
            'L_feat': L,
            'label': label,
            'lengths': lengths,
            'int2name': int2name,
            'missing_index': missing_index,
            'miss_type': miss_type
        }
    

class ConversationMissDataset(MultimodalMissDataset):
    """ (최종본) MMIN의 발화 데이터를 대화 단위로 재구성하는 클래스 """
    def __init__(self, opt, set_name):
        super().__init__(opt, set_name)
        self.conversation_samples = defaultdict(list)
        for idx, name_obj in enumerate(self.int2name):
            if isinstance(name_obj, np.ndarray): name_obj = name_obj[0]
            if isinstance(name_obj, bytes):
                name_str = name_obj.decode('utf-8')
            else:
                name_str = str(name_obj)
            conv_id = name_str.rsplit('_', 1)[0]
            self.conversation_samples[conv_id].append( (name_str, idx) )
        
        self.conversation_ids = sorted(list(self.conversation_samples.keys()))
        self.conversation_lengths = {cid: len(utts) for cid, utts in self.conversation_samples.items()}
        
        if set_name == 'trn':
             self.sorted_conversation_ids = sorted(self.conversation_ids, key=lambda cid: self.conversation_lengths[cid])
        else:
             self.sorted_conversation_ids = self.conversation_ids
        print(f"==> Conversation Dataloader init: [{set_name}] Loaded {len(self.conversation_ids)} conversations.")

    def __len__(self):
        # 검증/테스트 시에는 모든 미싱 케이스를 고려
        return len(self.sorted_conversation_ids) * (len(self.missing_index) if self.set_name != 'trn' else 1)

    def __getitem__(self, index):
        if self.set_name != 'trn':
            conv_idx = index // len(self.missing_index)
            miss_idx = index % len(self.missing_index)
        else:
            conv_idx = index
            miss_idx = random.choice(list(range(len(self.missing_index))))

        missing_index = torch.tensor(self.missing_index[miss_idx]).long()
        miss_type = self.miss_type[miss_idx]
        conv_id = self.sorted_conversation_ids[conv_idx]
        utterance_info_list = self.conversation_samples[conv_id]
        
        conv_data_list = []
        for utt_name, original_idx in utterance_info_list:
            label = torch.tensor(self.label[original_idx])
            A_feat = torch.from_numpy(self.all_A[utt_name][()]).float()
            V_feat = torch.from_numpy(self.all_V[utt_name][()]).float()
            L_feat = torch.from_numpy(self.all_L[utt_name][()]).float()
            conv_data_list.append({
                'A_feat': A_feat, 'V_feat': V_feat, 'L_feat': L_feat,
                'label': label, 'int2name': utt_name,
                'missing_index': missing_index, 'miss_type': miss_type
            })
        return conv_data_list

def conversation_collate_fn(batch):
    """ (최종본) 대화 배치를 4D 텐서 '딕셔너리'로 변환하는 함수 """
    # 비어있는 대화가 batch에 포함된 경우 예외 처리
    batch = [conv for conv in batch if conv]
    if not batch:
        return None # 처리할 데이터가 없으면 None 반환

    max_convo_len = max([len(conv) for conv in batch])
    if max_convo_len == 0: return None
    
    max_frame_a = max([utt['A_feat'].shape[0] for conv in batch for utt in conv if utt['A_feat'].shape[0] > 0], default=1)
    max_frame_v = max([utt['V_feat'].shape[0] for conv in batch for utt in conv if utt['V_feat'].shape[0] > 0], default=1)
    max_frame_l = max([utt['L_feat'].shape[0] for conv in batch for utt in conv if utt['L_feat'].shape[0] > 0], default=1)

    dim_a = batch[0][0]['A_feat'].shape[1]
    dim_v = batch[0][0]['V_feat'].shape[1]
    dim_l = batch[0][0]['L_feat'].shape[1]
    
    A_feat_batch = torch.zeros(len(batch), max_convo_len, max_frame_a, dim_a)
    V_feat_batch = torch.zeros(len(batch), max_convo_len, max_frame_v, dim_v)
    L_feat_batch = torch.zeros(len(batch), max_convo_len, max_frame_l, dim_l)
    labels_batch = torch.zeros(len(batch), max_convo_len)
    umask_batch = torch.zeros(len(batch), max_convo_len)
    
    missing_indices, miss_types = [], []
    
    for i, conv_list in enumerate(batch):
        if not conv_list: continue # 비어있는 대화는 건너뜀
        true_len = len(conv_list)
        umask_batch[i, :true_len] = 1
        missing_indices.append(conv_list[0]['missing_index'].unsqueeze(0))
        miss_types.append(conv_list[0]['miss_type'])
        for j, utt_data in enumerate(conv_list):
            A_feat_batch[i, j, :utt_data['A_feat'].shape[0], :] = utt_data['A_feat']
            V_feat_batch[i, j, :utt_data['V_feat'].shape[0], :] = utt_data['V_feat']
            L_feat_batch[i, j, :utt_data['L_feat'].shape[0], :] = utt_data['L_feat']
            labels_batch[i, j] = utt_data['label']

    # ============= 디버깅 코드 추가 =============
    """
    print("\n--- Shape Check @ collate_fn (데이터 공장 출고 직전) ---")
    print(f"A_feat_batch shape: {A_feat_batch.shape}")
    print(f"V_feat_batch shape: {V_feat_batch.shape}")
    print(f"L_feat_batch shape: {L_feat_batch.shape}")
    print(f"umask_batch shape: {umask_batch.shape}")
    print("---------------------------------------------------\n")
    """
    
    return {
        'A_feat': A_feat_batch, 'V_feat': V_feat_batch, 'L_feat': L_feat_batch,
        'label': labels_batch, 'umask': umask_batch,
        'missing_index': torch.cat(missing_indices, dim=0), 'miss_type': miss_types
    }



if __name__ == '__main__':
    class test:
        cvNo = 1
        A_type = "covarep"
        V_type = "facet"
        L_type = "bert"
        norm_method = 'trn'


    opt = test()
    print('Reading from dataset:')
    a = MultimodalMissDataset(opt, set_name='trn')
    print()
    data = next(iter(a))
    for k, v in data.items():
        if k not in ['int2name', 'label']:
            print(k, v.shape, torch.sum(v))
        else:
            print(k, v)
    print('Reading from dataloader:')
    x = [a[i] for i in range(128)]
    print('each one:')
    for i, _x in enumerate(x):
        print(_x['missing_index'], _x['miss_type'])
    for i, _x in enumerate(x):
        print(i, ':')
        for k, v in _x.items():
            if k not in ['int2name', 'label', 'missing_index']:
                print(k, v.shape, torch.sum(v))
            else:
                print(k, v)
    print('packed output')
    x = a.collate_fn(x)
    for k, v in x.items():
        if k not in ['int2name', 'label', 'miss_type']:
            print(k, v.shape, torch.sum(v))
        else:
            print(k, v)

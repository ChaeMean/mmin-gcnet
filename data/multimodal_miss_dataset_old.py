from torch.nn.utils.rnn import pad_sequence
import os
import json
import random
import torch
import numpy as np
import h5py
import re
from torch.nn.utils.rnn import pack_padded_sequence
from collections import OrderedDict
from data.base_dataset import BaseDataset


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
        parser.add_argument('--speaker_map_path', type=str, help='IEMOCAP 등에서 utt_id → speaker_id 맵을 담은 JSON 파일 경로')
        return parser

    def __init__(self, opt, set_name, speaker_map_path=None):
        ''' IEMOCAP dataset reader
            set_name in ['trn', 'val', 'tst']
        '''
        super().__init__(opt)

        self.n_speakers = opt.n_speakers

        # 1) IEMOCAP 등에서만 쓰일 화자 맵 로드
        import json
        # 1) 세션 단위 map 로드
        #    grouped JSON: {sess_id: [speaker_id0, speaker_id1, ...]}
        if speaker_map_path:
            with open(speaker_map_path, 'r', encoding='utf-8') as f:
                self.grouped_map = json.load(f)
        else:
            self.grouped_map = {}

        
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
            target_utt_id = self.int2name[feat_idx]
        else:
            feat_idx = index
            target_utt_id = self.int2name[feat_idx]
            _miss_i = random.choice(list(range(len(self.missing_index))))
            missing_index = torch.tensor(self.missing_index[_miss_i]).long()
            miss_type = self.miss_type[_miss_i]

        #vid 정렬 과정
        int2name = self.int2name[feat_idx]
        if isinstance(int2name, np.ndarray):
            val = int2name[0]
        else:
            val = int2name
        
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

        print("A_feat->",  np.shape(A_feat))
        print("V_feat->",  np.shape(V_feat))
        print("L_feat->",  np.shape(L_feat))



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
        conv_lengths = []
        speaker_ids_by_conv = []
        pad_id = self.n_speakers  # e.g., 2

        A = [sample['A_feat'] for sample in batch]
        V = [sample['V_feat'] for sample in batch]
        L = [sample['L_feat'] for sample in batch]

        lengths = torch.tensor([len(sample) for sample in A]).long()

        A = pad_sequence(A, batch_first=True, padding_value=0)
        V = pad_sequence(V, batch_first=True, padding_value=0)
        L = pad_sequence(L, batch_first=True, padding_value=0)
        print("A_feat->",  np.shape(A))


        label = torch.stack([sample['label'] for sample in batch], dim=0)
        int2name = [sample['int2name'] for sample in batch]
        missing_index = torch.cat([sample['missing_index'].unsqueeze(0) for sample in batch], axis=0)
        miss_type = [sample['miss_type'] for sample in batch]

        # ────────────────────────────────────────────────────────────
        def _to_str(x):
            # numpy.bytes_, bytes
            if isinstance(x, (bytes, np.bytes_)):
                return x.decode('utf-8')
            # numpy.ndarray (예: shape (1,))
            if isinstance(x, np.ndarray):
                item = x.item()
                return _to_str(item)
            return str(x)

        conv_ids = [ _to_str(s).split('$_$')[0] for s in int2name ]  # 예: "c7UH_rxdZv4"
        # 배치 내에서 conv_id별 발화 개수(seq_len) 계산

        seq_lens = []
        for cid in conv_ids:
            if not hasattr(self, '_seq_len_map'):
                all_names = [_to_str(x) for x in self.int2name]
                from collections import defaultdict
                m = defaultdict(int)
                for name in all_names:
                    m[name.split('$_$')[0]] += 1
                self._seq_len_map = dict(m)
            seq_lens.append(self._seq_len_map.get(cid, 1))  # 못찾으면 1로 fallback

        seq_lengths = torch.tensor(seq_lens, dtype=torch.long)  # [B]
        print("seq_lengths->", seq_lengths)
        T_max = int(seq_lengths.max().item())

        # umask: [B, T_max]  (유효=1, 패딩=0)
        umask_rows = []
        for l in seq_lengths.tolist():
            umask_rows.append([1]*l + [0]*(T_max - l))
        utterance_mask = torch.tensor(umask_rows, dtype=torch.long)

        # speaker_mask(qmask 인덱스형): MOSI=단일화자 → 본문 0, 패딩 2
        qmask_rows = []
        for l in seq_lengths.tolist():
            qmask_rows.append([0]*l + [2]*(T_max - l))
        speaker_mask = torch.tensor(qmask_rows, dtype=torch.long)
        print("speaker_mask->", speaker_mask)

        def pool_utterance(x):
            # numpy → torch 변환
            if not torch.is_tensor(x):
                x = torch.as_tensor(x)

            # 기대 형태: [T, F, D] 또는 [T, D, F] 또는 [T, D] 혹은 [T]
            if x.dim() == 3:
                # 프레임 축 하나만 평균해야 합니다.
                # 보통 마지막 축이 feature, 가운데 축이 frame인 경우가 많습니다.
                # 현재 로그 A_feat: [16, 50, 5] -> (추측) [B=16, F=50, D=5]처럼 보임
                # 이럴 땐 frame=1축을 평균: -> [T, D]
                x = x.mean(dim=2)          # [T, D]
            elif x.dim() == 2:
                # 이미 [T, D]이면 그대로 사용
                pass
            elif x.dim() == 1:
                # [T]이면 D=1로 확장 → [T, 1]
                x = x.unsqueeze(-1)
            else:
                raise ValueError(f"Unexpected shape for utterance: {tuple(x.shape)}")

            # 최종 보장: 2D
            assert x.dim() == 2, f"pool_utterance must return [T, D], got {tuple(x.shape)}"
            return x.float()

        # 1) 샘플마다 [T_utt, D]를 리스트로 모음
        A_utts = [pool_utterance(b['A_feat']) for b in batch]  # 각 샘플: [T_utt, D]
        print("A_utts->", np.shape(A_utts))
        V_utts = [pool_utterance(b['V_feat']) for b in batch]
        print("A_utts->", np.shape(A_utts))
        L_utts = [pool_utterance(b['L_feat']) for b in batch]
        print("A_utts->", np.shape(A_utts))

        # 디버그(확실): 각 원소가 2D인지 확인
        shapesA = [tuple(x.shape) for x in A_utts]
        assert all(len(s)==2 for s in shapesA), f"A_utts must be 2D tensors, got {shapesA[:3]}..."

        # 2) [B, T_max, D]로 패딩
        A_pad = pad_sequence(A_utts, batch_first=True, padding_value=0.0)  # [B, T_max, D]
        V_pad = pad_sequence(V_utts, batch_first=True, padding_value=0.0)
        L_pad = pad_sequence(L_utts, batch_first=True, padding_value=0.0)

        # 3) TGNN이 기대하는 [T, B, ?, D]로 변환 (여기선 ?=1)
        A_tgnn = A_pad.permute(1, 0, 2).unsqueeze(2)  # [T_max, B, 1, D]
        V_tgnn = V_pad.permute(1, 0, 2).unsqueeze(2)
        L_tgnn = L_pad.permute(1, 0, 2).unsqueeze(2)

        feat_gnn = torch.cat([A_tgnn, V_tgnn, L_tgnn], dim=-1)
        
        # ────────────────────────────────────────────────────────────


        return {
            'A_feat': A,
            'V_feat': V,
            'L_feat': L,
            'feat_gnn' : feat_gnn,
            'label': label,
            'lengths': lengths,
            'int2name': int2name,
            'missing_index': torch.stack([s['missing_index'] for s in batch], dim=0),
            'miss_type': miss_type,
            'seq_lengths':    seq_lengths,    # [B]
            'speaker_mask':   speaker_mask,   # [B, T_max]
            'utterance_mask': utterance_mask  # [B, T_max]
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

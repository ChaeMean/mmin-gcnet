import os
import time
import glob
import tqdm
import pickle
import random
import json
from typing import List
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import random
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence
from data.base_dataset import BaseDataset
from numpy.random import randint
from sklearn.preprocessing import OneHotEncoder


## copy from cpm-net
def random_mask(view_num, alldata_len, missing_rate):
    """Randomly generate incomplete data information, simulate partial view data with complete view data
    :param view_num:view number
    :param alldata_len:number of samples
    :param missing_rate:Defined in section 3.2 of the paper
    :return: Sn [alldata_len, view_num]
    """
    # print (f'==== generate random mask ====')
    one_rate = 1 - missing_rate      # missing_rate: 0.8; one_rate: 0.2

    if one_rate <= (1 / view_num): # 
        enc = OneHotEncoder(categories=[np.arange(view_num)])
        view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray() # only select one view [avoid all zero input]
        return view_preserve # [samplenum, viewnum=2] => one value set=1, others=0

    if one_rate == 1:
        matrix = randint(1, 2, size=(alldata_len, view_num)) # [samplenum, viewnum=2] => all ones
        return matrix

    ## for one_rate between [1 / view_num, 1] => can have multi view input
    ## ensure at least one of them is avaliable 
    ## since some sample is overlapped, which increase difficulties
    error = 1
    while error >= 0.005:

        ## gain initial view_preserve
        enc = OneHotEncoder(categories=[np.arange(view_num)])
        view_preserve = enc.fit_transform(randint(0, view_num, size=(alldata_len, 1))).toarray() # [samplenum, viewnum=2] => one value set=1, others=0

        ## further generate one_num samples
        one_num = view_num * alldata_len * one_rate - alldata_len  # left one_num after previous step
        ratio = one_num / (view_num * alldata_len)                 # now processed ratio
        # print (f'first ratio: {ratio}')
        matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(int) # based on ratio => matrix_iter
        a = np.sum(((matrix_iter + view_preserve) > 1).astype(int)) # a: overlap number
        one_num_iter = one_num / (1 - a / one_num)
        ratio = one_num_iter / (view_num * alldata_len)
        # print (f'second ratio: {ratio}')
        matrix_iter = (randint(0, 100, size=(alldata_len, view_num)) < int(ratio * 100)).astype(int)
        matrix = ((matrix_iter + view_preserve) > 0).astype(int)
        ratio = np.sum(matrix) / (view_num * alldata_len)
        # print (f'third ratio: {ratio}')
        error = abs(one_rate - ratio)
        
    return matrix



class CMUMOSIMissDataset(BaseDataset):
    @staticmethod
    def modify_commandline_options(parser, isTrain=None):
        parser.add_argument('--cvNo', type=int, help='which cross validation set')
        parser.add_argument('--output_dim', type=int, help='how many label types in this dataset')
        parser.add_argument('--norm_method', type=str, choices=['utt', 'trn'], help='how to normalize input comparE feature')
        return parser
    
    def __init__(self, opt, set_name):
        ''' IEMOCAP dataset reader
            set_name in ['trn', 'val', 'tst']
        '''
        super().__init__(opt)

        # record & load basic settings 
        cvNo = opt.cvNo
        self.mask_rate = opt.mask_rate
        self.set_name = set_name
        pwd = os.path.abspath(__file__)
        pwd = os.path.dirname(pwd)
        config = json.load(open(os.path.join(pwd, 'config', 'CMUMOSI_config.json')))
        # load feature
        self.all_A = np.load(os.path.join(config['feature_root'], 'A', str(opt.cvNo), f'{set_name}.npy'), 'r')
        self.all_V = np.load(os.path.join(config['feature_root'], 'V', str(opt.cvNo), f'{set_name}.npy'), 'r')
        self.all_L = np.load(os.path.join(config['feature_root'], 'L', str(opt.cvNo), f'{set_name}.npy'), 'r')
        # load target
        label_path = os.path.join(config['target_root'], f'{cvNo}', f"{set_name}_label.npy")
        int2name_path = os.path.join(config['target_root'], f'{cvNo}', f"{set_name}_int2name.npy")
        self.label = np.load(label_path)
        self.int2name = np.load(int2name_path)
        # make missing index
        samplenum = len(self.label)
        self.maskmatrix = random_mask(3, samplenum, self.mask_rate) # [samplenum, view_num]

        self.manual_collate_fn = False

    def __getitem__(self, index):
        
        maskseq = self.maskmatrix[index] # (3, )
        missing_index = torch.LongTensor(maskseq) # (3, ) [1,1,1]; maskrate=1=>[0,0,0]

        int2name = self.int2name[index]
        ###############
        # label = torch.tensor(self.label[index])
        label = torch.tensor(self.label[index]).float()
        ###############
        A_feat = torch.tensor(self.all_A[index]).float()
        V_feat = torch.tensor(self.all_V[index]).float()
        L_feat = torch.tensor(self.all_L[index]).float()
        return {
            'A_feat': A_feat, 
            'V_feat': V_feat,
            'L_feat': L_feat,
            'label': label,
            'int2name': int2name,
            'missing_index': missing_index
        }
    
    def __len__(self):
        return len(self.label)
    

def read_data(label_path, feature_root):

    ## gain (names, speakers)
    names = []
    videoIDs, videoLabels, videoSpeakers, videoSentences, trainVids, valVids, testVids = pickle.load(open(label_path, "rb"), encoding='latin1')
    for ii, vid in enumerate(videoIDs):
        uids_video = videoIDs[vid]
        names.extend(uids_video)

    ## (names, speakers) => features
    features = []
    feature_dim = -1
    for ii, name in enumerate(names):
        feature = []
        feature_path = os.path.join(feature_root, name+'.npy')
        feature_dir = os.path.join(feature_root, name)
        if os.path.exists(feature_path):
            single_feature = np.load(feature_path)
            single_feature = single_feature.squeeze() # [Dim, ] or [Time, Dim]
            feature.append(single_feature)
            feature_dim = max(feature_dim, single_feature.shape[-1])
        else: ## exists dir, faces
            facenames = os.listdir(feature_dir)
            for facename in sorted(facenames):
                facefeat = np.load(os.path.join(feature_dir, facename))
                feature_dim = max(feature_dim, facefeat.shape[-1])
                feature.append(facefeat)
        # sequeeze features
        single_feature = np.array(feature).squeeze()
        if len(single_feature) == 0:
            single_feature = np.zeros((feature_dim, ))
        elif len(single_feature.shape) == 2:
            single_feature = np.mean(single_feature, axis=0)
        features.append(single_feature)

    ## save (names, features)
    print (f'Input feature {os.path.basename(feature_root)} ===> dim is {feature_dim}; No. sample is {len(names)}')
    assert len(names) == len(features), f'Error: len(names) != len(features)'
    name2feats = {}
    for ii in range(len(names)):
        name2feats[names[ii]] = features[ii]

    return name2feats, feature_dim


class CMUMOSIDataset(Dataset):

    def __init__(self, label_path, audio_root, text_root, video_root):

        ## read utterance feats
        name2audio, adim = read_data(label_path, audio_root)
        name2text, tdim = read_data(label_path, text_root)
        name2video, vdim = read_data(label_path, video_root)
        self.adim = adim
        self.tdim = tdim
        self.vdim = vdim

        ## gain video feats
        self.max_len = -1
        self.videoAudioHost = {}
        self.videoTextHost = {}
        self.videoVisualHost = {}
        self.videoAudioGuest = {}
        self.videoTextGuest = {}
        self.videoVisualGuest = {}
        self.videoLabelsNew = {}
        self.videoSpeakersNew = {}
        self.videoIDs, self.videoLabels, self.videoSpeakers, self.videoSentences, self.trainVids, self.valVids, self.testVids = pickle.load(open(label_path, "rb"), encoding='latin1')

        self.vids = []
        for vid in sorted(self.trainVids): self.vids.append(vid)
        for vid in sorted(self.valVids): self.vids.append(vid)
        for vid in sorted(self.testVids): self.vids.append(vid)

        for ii, vid in enumerate(sorted(self.videoIDs)):
            uids = self.videoIDs[vid]
            labels = self.videoLabels[vid]
            speakers = self.videoSpeakers[vid]

            self.max_len = max(self.max_len, len(uids))
            speakermap = {'': 0}
            self.videoAudioHost[vid] = []
            self.videoTextHost[vid] = []
            self.videoVisualHost[vid] = []
            self.videoAudioGuest[vid] = []
            self.videoTextGuest[vid] = []
            self.videoVisualGuest[vid] = []
            self.videoLabelsNew[vid] = []
            self.videoSpeakersNew[vid] = []
            for ii, uid in enumerate(uids):
                self.videoAudioHost[vid].append(name2audio[uid])
                self.videoTextHost[vid].append(name2text[uid])
                self.videoVisualHost[vid].append(name2video[uid])
                self.videoAudioGuest[vid].append(np.zeros((self.adim, )))
                self.videoTextGuest[vid].append(np.zeros((self.tdim, )))
                self.videoVisualGuest[vid].append(np.zeros((self.vdim, )))
                self.videoLabelsNew[vid].append(labels[ii])
                self.videoSpeakersNew[vid].append(speakermap[speakers[ii]])
            self.videoAudioHost[vid] = np.array(self.videoAudioHost[vid])
            self.videoTextHost[vid] = np.array(self.videoTextHost[vid])
            self.videoVisualHost[vid] = np.array(self.videoVisualHost[vid])
            self.videoAudioGuest[vid] = np.array(self.videoAudioGuest[vid])
            self.videoTextGuest[vid] = np.array(self.videoTextGuest[vid])
            self.videoVisualGuest[vid] = np.array(self.videoVisualGuest[vid])
            self.videoLabelsNew[vid] = np.array(self.videoLabelsNew[vid])
            self.videoSpeakersNew[vid] = np.array(self.videoSpeakersNew[vid])


    ## return host(A, T, V) and guest(A, T, V)
    def __getitem__(self, index):
        vid = self.vids[index]
        maskseq = self.maskmatrix[index] # (3, )
        missing_index = torch.LongTensor(maskseq) # (3, ) [1,1,1]; maskrate=1=>[0,0,0]

        int2name = self.int2name[index]
        ###############
        # label = torch.tensor(self.label[index])
        label = torch.tensor(self.label[index]).float()
        ###############
        A_feat = torch.tensor(self.all_A[index]).float()
        V_feat = torch.tensor(self.all_V[index]).float()
        L_feat = torch.tensor(self.all_L[index]).float()
        return {
            torch.FloatTensor(self.videoAudioHost[vid]),\
               torch.FloatTensor(self.videoTextHost[vid]),\
               torch.FloatTensor(self.videoVisualHost[vid]),\
               torch.FloatTensor(self.videoAudioGuest[vid]),\
               torch.FloatTensor(self.videoTextGuest[vid]),\
               torch.FloatTensor(self.videoVisualGuest[vid]),\
               torch.FloatTensor(self.videoSpeakersNew[vid]),\
               torch.FloatTensor([1]*len(self.videoLabelsNew[vid])),\
               torch.FloatTensor(self.videoLabelsNew[vid]),\
               vid,
                'A_feat': A_feat, 
                'V_feat': V_feat,
                'L_feat': L_feat,
                'label': label,
                'int2name': int2name,
                'missing_index': missing_index,
            
            }


    def __len__(self):
        return len(self.vids)

    def get_featDim(self):
        print (f'audio dimension: {self.adim}; text dimension: {self.tdim}; video dimension: {self.vdim}')
        return self.adim, self.tdim, self.vdim

    def get_maxSeqLen(self):
        print (f'max seqlen: {self.max_len}')
        return self.max_len

    def collate_fn(self, data):
        datnew = {}
        dat = pd.DataFrame(data)

        # __getitem__에서 반환하는 텐서는 (Seq_Len, Dim) 형태입니다.
        lengths = torch.LongTensor([sample.shape[0] for sample in dat[1]]) # TextHost 기준
        datnew['lengths'] = lengths

        # 3D 시퀀스 데이터 패딩 (Host)
        datnew['A_feat_seq'] = pad_sequence(dat[0], batch_first=True)
        datnew['L_feat_seq'] = pad_sequence(dat[1], batch_first=True)
        datnew['V_feat_seq'] = pad_sequence(dat[2], batch_first=True)

        # 레이블은 마지막 프레임의 값을 사용 (GCNet 방식)
        labels = [sample[-1] for sample in dat[8]] # (B, 1) 형태의 리스트
        datnew['label'] = torch.stack(labels).squeeze(-1) # (B,)
        
        datnew['vids'] = dat[9].tolist()

        # [신규] 'qmask' (패딩 마스크) 생성 (B, Seq_Len)
        batch_size, max_len = datnew['L_feat_seq'].shape[:2]
        qmask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for i, length in enumerate(lengths):
            qmask[i, :length] = True
        datnew['qmask'] = qmask

        # MMIN의 'missing' 로직을 위한 임시 인덱스 (이 데이터셋은 missing을 미지원)
        datnew['missing_index'] = torch.ones(batch_size, 3).long() # (B, 3)

        return datnew
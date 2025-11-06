import os
import time
import glob
import pickle
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import RGCNConv, GraphConv


## for reconstruction [only recon loss on miss part]
class MaskedReconLoss(nn.Module):

    def __init__(self):
        super(MaskedReconLoss, self).__init__()
        self.loss = nn.MSELoss(reduction='none')

    def forward(self, recon_input, target_input, input_mask, umask, adim, tdim, vdim):
        """ ? => refer to spk and modality
        recon_input  -> ? * [seqlen, batch, dim]
        target_input -> ? * [seqlen, batch, dim]
        input_mask   -> ? * [seqlen, batch, dim]
        umask        -> [batch, seqlen]
        """
        assert len(recon_input) == 1
        recon = recon_input[0] # [seqlen, batch, dim]
        target = target_input[0] # [seqlen, batch, dim]
        mask = input_mask[0] # [seqlen, batch, 3]

        # umask를 (seqlen, batch, 1) 형태로 변환하여 브로드캐스팅이 가능하도록 합니다.
        umask_ = umask.permute(1,0).unsqueeze(-1)
        
        # 각 모달리티별 마스크를 (seqlen, batch, 1) 형태로 추출합니다.
        A_miss_index = mask[:,:,0].unsqueeze(-1)
        L_miss_index = mask[:,:,1].unsqueeze(-1)
        V_miss_index = mask[:,:,2].unsqueeze(-1)

        A_rec = recon[:,:,:adim]
        L_rec = recon[:,:,adim:adim+tdim]
        V_rec = recon[:,:,adim+tdim:]

        A_full = target[:,:,:adim]
        L_full = target[:,:,adim:adim+tdim]
        V_full = target[:,:,adim+tdim:]

        # umask를 적용하여 패딩된 부분은 손실 계산에서 제외하고,
        # miss_index를 적용하여 원래 존재했던 모달리티에 대한 복원 손실은 0으로 만듭니다.
        loss_recon1 = torch.sum(self.loss(A_rec * umask_, A_full * umask_) * -1 * (A_miss_index - 1))
        loss_recon2 = torch.sum(self.loss(L_rec * umask_, L_full * umask_) * -1 * (L_miss_index - 1))
        loss_recon3 = torch.sum(self.loss(V_rec * umask_, V_full * umask_) * -1 * (V_miss_index - 1))
        
        # 실제 누락된 모달리티 요소의 총 개수로 나누어 평균을 냅니다.
        # (input_mask에서 0인 부분의 합)
        num_missing_elements = torch.sum(-1 * (mask - 1) * umask_)
        if num_missing_elements == 0:
            return torch.tensor(0.0).to(recon.device)

        loss_recon = (loss_recon1 + loss_recon2 + loss_recon3) / num_missing_elements
        return loss_recon


## iemocap loss function: same with CE loss
class MaskedCELoss(nn.Module):

    def __init__(self):
        super(MaskedCELoss, self).__init__()
        self.loss = nn.NLLLoss(reduction='sum')

    def forward(self, pred, target, umask):
        """
        pred -> [batch*seq_len, n_classes]
        target -> [batch*seq_len]
        umask -> [batch, seq_len]
        """
        umask = umask.view(-1,1) # [batch*seq_len, 1]
        target = target.view(-1,1) # [batch*seq_len, 1]
        pred = F.log_softmax(pred, 1) # [batch*seqlen, n_classes]
        loss = self.loss(pred*umask, (target*umask).squeeze().long()) / torch.sum(umask) 
        return loss


## for cmumosi and cmumosei loss calculation
class MaskedMSELoss(nn.Module):

    def __init__(self):
        super(MaskedMSELoss, self).__init__()
        self.loss = nn.MSELoss(reduction='sum')

    def forward(self, pred, target, umask):
        """
        pred -> [batch*seq_len]
        target -> [batch*seq_len]
        umask -> [batch*seq_len]
        """
        pred = pred.view(-1, 1) # [batch*seq_len, 1]
        target = target.view(-1, 1) # [batch*seq_len, 1]
        umask = umask.view(-1, 1) # [batch*seq_len, 1]
        loss = self.loss(pred*umask, target*umask) / torch.sum(umask)
        return loss
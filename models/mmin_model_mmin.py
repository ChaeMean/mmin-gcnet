import torch
import os
import json
from collections import OrderedDict
import torch.nn.functional as F
from models.base_model import BaseModel
from models.networks.fc import FcEncoder
from models.networks.lstm import LSTMEncoder
from models.networks.textcnn import TextCNN
from models.networks.classifier import FcClassifier
from models.networks.autoencoder import ResidualAE
from models.utt_fusion_model import UttFusionModel
from .utils.config import OptConfig
from torch import nn
from .gcnet.model import GraphModel
from models.gcnet.graph import batch_graphify
from models.gcnet.model import GraphNetwork
from models.gcnet.module import MatchingAttention
from .gcnet.loss import MaskedReconLoss
import time


class MMINModel(BaseModel):
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.add_argument('--input_dim_a', type=int, default=130, help='acoustic input dim')
        parser.add_argument('--input_dim_l', type=int, default=1024, help='lexical input dim')
        parser.add_argument('--input_dim_v', type=int, default=384, help='lexical input dim')
        parser.add_argument('--embd_size_a', default=128, type=int, help='audio model embedding size')
        parser.add_argument('--embd_size_l', default=128, type=int, help='text model embedding size')
        parser.add_argument('--embd_size_v', default=128, type=int, help='visual model embedding size')
        parser.add_argument('--embd_method_a', default='maxpool', type=str, choices=['last', 'maxpool', 'attention'], \
            help='audio embedding method,last,mean or atten')
        parser.add_argument('--embd_method_v', default='maxpool', type=str, choices=['last', 'maxpool', 'attention'], \
            help='visual embedding method,last,mean or atten')
        parser.add_argument('--AE_layers', type=str, default='128,64,32', help='256,128 for 2 layers with 256, 128 nodes respectively')
        parser.add_argument('--n_blocks', type=int, default=3, help='number of AE blocks')
        parser.add_argument('--cls_layers', type=str, default='128,128', help='256,128 for 2 layers with 256, 128 nodes respectively')
        parser.add_argument('--dropout_rate', type=float, default=0.3, help='rate of dropout')
        parser.add_argument('--bn', action='store_true', help='if specified, use bn layers in FC')
        parser.add_argument('--pretrained_path', type=str, help='where to load pretrained encoder network')
        parser.add_argument('--ce_weight', type=float, default=1.0, help='weight of ce loss')
        parser.add_argument('--mse_weight', type=float, default=1.0, help='weight of mse loss')
        parser.add_argument('--cycle_weight', type=float, default=1.0, help='weight of cycle loss')
        parser.add_argument('--recon_weight', type=float, default=1.0, help='weight of recon_weight loss')

        parser.add_argument('--share_weight', action='store_true', help='share weight of forward and backward autoencoders')

        ## Params for GCNet+++
        parser.add_argument('--base_model', type=str, default='LSTM', choices=['LSTM', 'GRU'],
                            help='base recurrent model, must be one of LSTM/GRU')
        parser.add_argument('--hidden', type=int, default=128, 
                            help='hidden size for GCNet LSTM base model') # <<-- 이 줄이 빠졌을 가능성이 높습니다. 추가해주세요.
        parser.add_argument('--time_attn', action='store_true', default=False,
                            help='whether to use nodal attention in graph model: Equation 4,5,6 in Paper')
        parser.add_argument('--windowp', type=int, default=6,
                            help='context window size for constructing edges in graph model for past utterances, -1: fully connect')
        parser.add_argument('--windowf', type=int, default=6,
                            help='context window size for constructing edges in graph model for future utterances, -1: fully connect')
        parser.add_argument('--graph_hidden', type=int, default=128, help='hidden size for GCNet Graph')
        parser.add_argument('--n_speakers', type=int, default=1, help='number of speakers [defined by args.dataset]')
        parser.add_argument('--use_conversation_loader', action='store_true',
                            help='If specified, use the new ConversationMissDataset for GCNet integration')
        #parser.add_argument('--n_classes', type=int, default=2, help='number of classes [defined by args.dataset]')
        return parser

    def __init__(self, opt):
        """Initialize the LSTM autoencoder class
        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """

        super().__init__(opt)
        # our expriment is on 10 fold setting, teacher is on 5 fold setting, the train set should match
        self.loss_names = ['regression', 'mse', 'cycle', 'gcnet_recon']
        self.model_names = ['A', 'V', 'L', 'C', 'AE', 'AE_cycle']
        
        # acoustic model
        self.netA = LSTMEncoder(opt.input_dim_a, opt.embd_size_a, embd_method=opt.embd_method_a)
        # lexical model
        self.netL = TextCNN(opt.input_dim_l, opt.embd_size_l)
        # visual model
        self.netV = LSTMEncoder(opt.input_dim_v, opt.embd_size_v , opt.embd_method_v)
        # AE model
        AE_layers = list(map(lambda x: int(x), opt.AE_layers.split(',')))
        AE_input_dim = opt.embd_size_a + opt.embd_size_v + opt.embd_size_l

        #--------------------
        # GCNet의 입력 차원은 MMIN 인코더 출력의 합
        gcnet_input_dim = opt.embd_size_a + opt.embd_size_l + opt.embd_size_v
        self.netgcnet = GraphModel(base_model='LSTM', adim=gcnet_input_dim, tdim=0, vdim=0,
                                D_e=opt.hidden, graph_hidden_size=opt.graph_hidden,
                                n_speakers=1, window_past=-1, window_future=-1, n_classes=1,
                                dropout=opt.dropout_rate, time_attn=True, no_cuda=(self.gpu_ids is None))
        


        self.netAE = ResidualAE(
            layers=AE_layers,  # keep original block config
            n_blocks=opt.n_blocks,  # same number of residual blocks
            input_dim=AE_input_dim,  # expanded input dimension
            dropout=0,  # or original dropout
            use_bn=False  # same as before
        )
        
        device = torch.device('cuda' if opt.cuda else 'cpu')
        #self.graph_temp = self.graph_temp.to(device)
        #self.graph_speak = self.graph_speak.to(device)

        if opt.share_weight:
            # share forward/backward weights
            self.netAE_cycle = self.netAE
            # drop 'AE_cycle' so optimizer only sees one group
            self.model_names.remove('AE_cycle') #pop(-1)->remove
        else:
            # separate forward/backward autoencoders
            self.netAE_cycle = ResidualAE(layers=AE_layers,n_blocks=opt.n_blocks,
            input_dim=AE_input_dim,dropout=0,use_bn=False)

        mmin_latent_dim = AE_layers[-1] * opt.n_blocks
        gcnet_hidden_dim = 2 * opt.hidden + opt.graph_hidden
        # new_cls_input_dim = mmin_latent_dim + gcnet_hidden_dim
        new_cls_input_dim = mmin_latent_dim
        self.netC = nn.Linear(new_cls_input_dim, 1) # 새로운 차원으로 재정의

        # self.model_names 리스트에 'gcnet' 추가
        self.model_names = ['A', 'V', 'L', 'C', 'AE', 'AE_cycle', 'gcnet']


        if self.isTrain:
            self.load_pretrained_encoder(opt)
            #self.criterion_ce = torch.nn.CrossEntropyLoss()
            self.criterion_regression = torch.nn.MSELoss()
            self.criterion_mse = torch.nn.MSELoss()
            self.criterion_gcnet_recon = MaskedReconLoss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            # 옵티마이저에 gcnet 파라미터 추가
            paremeters = [{'params': getattr(self, 'net'+net).parameters()} for net in self.model_names]
            self.optimizer = torch.optim.Adam(paremeters, lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer)
            self.output_dim = opt.output_dim
            #self.ce_weight = opt.ce_weight
            self.regression_weight = opt.ce_weight
            self.mse_weight = opt.mse_weight
            self.cycle_weight = opt.cycle_weight
            self.gcnet_recon_weight = opt.recon_weight


        # modify save_dir
        self.save_dir = os.path.join(self.save_dir, str(opt.cvNo))
        if not os.path.exists(self.save_dir):
            os.mkdir(self.save_dir)
    
    def load_pretrained_encoder(self, opt):
        print('Init parameter from {}'.format(opt.pretrained_path))
        pretrained_path = os.path.join(opt.pretrained_path, str(opt.cvNo))
        pretrained_config_path = os.path.join(opt.pretrained_path, 'train_opt.conf')
        pretrained_config = self.load_from_opt_record(pretrained_config_path)
        pretrained_config.isTrain = False                             # teacher model should be in test mode
        pretrained_config.gpu_ids = opt.gpu_ids                       # set gpu to the same
        self.pretrained_encoder = UttFusionModel(pretrained_config)
        self.pretrained_encoder.load_networks_cv(pretrained_path)
        self.pretrained_encoder.cuda()
        self.pretrained_encoder.eval()
    
    def post_process(self):
        # called after model.setup()
        def transform_key_for_parallel(state_dict):
            return OrderedDict([('module.'+key, value) for key, value in state_dict.items()])
        if self.isTrain:
            print('[ Init ] Load parameters from pretrained encoder network')
            f = lambda x: transform_key_for_parallel(x)
            self.netA.load_state_dict(f(self.pretrained_encoder.netA.state_dict()))
            self.netV.load_state_dict(f(self.pretrained_encoder.netV.state_dict()))
            self.netL.load_state_dict(f(self.pretrained_encoder.netL.state_dict()))
        
    def load_from_opt_record(self, file_path):
        opt_content = json.load(open(file_path, 'r'))
        opt = OptConfig()
        opt.load(opt_content)
        return opt

    def set_input(self, input):
        for key, value in input.items():
            # 값이 torch.Tensor 타입인 경우에만 GPU로 이동시킵니다.
            if isinstance(value, torch.Tensor):
                setattr(self, key, value.to(self.device))
            else:
                # 텐서가 아닌 경우 (예: miss_type 리스트)는 그대로 저장합니다.
                setattr(self, key, value)

    def forward(self):
        B, T, F_a, D_a = self.A_feat.shape
        _, _, F_v, D_v = self.V_feat.shape
        _, _, F_l, D_l = self.L_feat.shape

        # 데이터를 발화 단위로 펼칩니다.
        A_feat_flat = self.A_feat.reshape(B*T, F_a, D_a)
        V_feat_flat = self.V_feat.reshape(B*T, F_v, D_v)
        L_feat_flat = self.L_feat.reshape(B*T, F_l, D_l)

        # missing_index도 (B*T, 3) 형태로 펼쳐줍니다.
        missing_index_flat = self.missing_index.unsqueeze(1).repeat(1, T, 1).reshape(B*T, 3)

        # A modality
        A_miss_index = missing_index_flat[:, 0].unsqueeze(1).unsqueeze(2)
        self.A_miss_flat = A_feat_flat * A_miss_index
        self.A_reverse = A_feat_flat * -1 * (A_miss_index - 1)
        # V modality
        V_miss_index = missing_index_flat[:, 1].unsqueeze(1).unsqueeze(2)
        self.V_miss_flat = V_feat_flat * V_miss_index
        self.V_reverse = V_feat_flat * -1 * (V_miss_index - 1)
        # L modality
        L_miss_index = missing_index_flat[:, 2].unsqueeze(1).unsqueeze(2)
        self.L_miss_flat = L_feat_flat * L_miss_index
        self.L_reverse = L_feat_flat * -1 * (L_miss_index - 1)
        
        # 3. MMIN 인코더 통과 (프레임 시퀀스 -> 발화 벡터)
        mmin_encoder_start = time.time()
        utt_embd_a = self.netA(self.A_miss_flat)
        utt_embd_v = self.netV(self.V_miss_flat)
        utt_embd_l = self.netL(self.L_miss_flat)
        
        self.feat_fusion_miss = torch.cat([utt_embd_a, utt_embd_v, utt_embd_l], dim=-1)
        mmin_encoder_time = time.time() - mmin_encoder_start

        # 4. GCNet 입력 준비 및 실행
        # GCNet 입력을 위해 다시 대화 구조로 복원: (B*T, D) -> (B, T, D) -> (T, B, D)
        gcnet_start = time.time()
        gcnet_input = self.feat_fusion_miss.view(B, T, -1).permute(1, 0, 2)
        qmask = torch.zeros(B, T, device=self.device) # MOSI는 화자 1명
        lengths = self.umask.sum(dim=1).cpu().long().tolist()
        
        # GCNet의 base_model(LSTM)에 발화 임베딩 시퀀스를 입력
        # GCNet의 출력을 모두 받도록 수정
        log_prob, self.gcnet_recon_output, gcnet_hidden = self.netgcnet([gcnet_input], qmask, self.umask, lengths)
        gcnet_time = time.time() - gcnet_start

        # 5. MMIN 상상(Imagination) 모듈 통과
        mmin_ae_start = time.time()
        self.recon_fusion, mmin_latent = self.netAE(self.feat_fusion_miss)
        self.recon_cycle, _ = self.netAE_cycle(self.recon_fusion)
        mmin_ae_time = time.time() - mmin_ae_start
        
        # 6. 최종 융합 및 예측
        # gcnet_hidden: (T, B, D) -> (B, T, D) -> (B*T, D)
        final_fusion_pred_start = time.time()
        gcnet_hidden_flat = gcnet_hidden.permute(1, 0, 2).reshape(B * T, -1)
        # combined_latent = torch.cat([mmin_latent, gcnet_hidden_flat], dim=-1)
        combined_latent = mmin_latent # mmin_latent = [1008, 320], gcnet_hidden_flat = [1008, 384]
        # print('mmin_feat.shape = ', mmin_latent.shape)
        # exit()

        self.logits = self.netC(combined_latent)
        self.pred = self.logits
        self.label_flat = self.label.view(-1)
        self.umask_flat = self.umask.view(-1)
        final_fusion_pred_time = time.time() - final_fusion_pred_start

        teacher_start = time.time()
        if self.isTrain:
            with torch.no_grad():
                T_embd_A = self.pretrained_encoder.netA(self.A_reverse)
                T_embd_L = self.pretrained_encoder.netL(self.L_reverse)
                T_embd_V = self.pretrained_encoder.netV(self.V_reverse)
                self.T_embds = torch.cat([T_embd_A, T_embd_L, T_embd_V], dim=-1)
        teacher_time = time.time() - teacher_start if self.isTrain else 0

        #print(f"    [Forward] MMIN Enc: {mmin_encoder_time:.4f}s, GCNet: {gcnet_time:.4f}s, MMIN AE: {mmin_ae_time:.4f}s, Final Fusion+Pred: {final_fusion_pred_time:.4f}s, Teacher: {teacher_time:.4f}s")

    def backward(self):

        # 손실 계산 시작
        loss_calc_start = time.time()

        # 패딩되지 않은 실제 발화에 대해서만 loss 계산
        valid_indices = self.umask_flat == 1
        valid_logits = self.logits[valid_indices].squeeze()
        valid_labels = self.label_flat[valid_indices]

        if valid_logits.numel() > 0:
            # self.loss_l1 변수 이름이 loss_names와 일치하도록 수정
            self.loss_regression = self.regression_weight * self.criterion_regression(valid_logits, valid_labels)
        else:
            self.loss_regression = torch.tensor(0.0).to(self.device).requires_grad_()

        self.loss_mse = self.mse_weight * self.criterion_mse(self.T_embds, self.recon_fusion)
        self.loss_cycle = self.cycle_weight * self.criterion_mse(self.feat_fusion_miss.detach(), self.recon_cycle)

        # =========================================================================
        # ││               GCNet 복원 손실 계산 로직 (추가)                      ││
        # =========================================================================
        # 복원 대상(target)은 GCNet에 입력으로 들어갔던 발화 임베딩 시퀀스입니다.
        B, T = self.umask.shape
        target_embds = torch.cat([self.netA(self.A_miss_flat), 
                                  self.netV(self.V_miss_flat), 
                                  self.netL(self.L_miss_flat)], dim=-1)
        target_embds_for_loss = target_embds.view(B, T, -1).permute(1, 0, 2)

        # MMIN의 missing_index를 GCNet의 마스크 형태로 변환합니다.
        # (B, 3) -> (B, T, 3) -> (B*T, 3)
        input_mask_for_loss = self.missing_index.unsqueeze(0).repeat(T, 1, 1)
        
        # GCNet 복원 손실 계산
        self.loss_gcnet_recon = self.gcnet_recon_weight * self.criterion_gcnet_recon(
            self.gcnet_recon_output,      # 복원된 특징
            [target_embds_for_loss],      # 원본 특징
            [input_mask_for_loss], # 모달리티 마스크
            self.umask,                   # 발화 마스크
            self.opt.embd_size_a,         # 각 모달리티 차원 정보
            self.opt.embd_size_l,
            self.opt.embd_size_v
        )

        # loss = self.loss_regression + self.loss_mse + self.loss_cycle + self.loss_gcnet_recon
        loss = self.loss_regression + self.loss_mse + self.loss_cycle
        loss_calc_time = time.time() - loss_calc_start # <<-- [손실 계산 시간]
        
        # 역전파 시작
        backward_prop_start = time.time()
        loss.backward()
        backward_prop_time = time.time() - backward_prop_start # <<-- [역전파 시간]

        print(f"    [Backward] Loss Calc: {loss_calc_time:.4f}s, Backward Prop: {backward_prop_time:.4f}s")


    def optimize_parameters(self, epoch):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        # forward 시간 측정
        forward_start = time.time()
        self.forward()
        forward_time = time.time() - forward_start

        # optimizer zero_grad 시간 측정
        zero_grad_start = time.time()
        self.optimizer.zero_grad()
        zero_grad_time = time.time() - zero_grad_start

        # backward 시간 측정
        backward_start = time.time()
        self.backward()
        backward_time = time.time() - backward_start

        # optimizer step 시간 측정
        step_start = time.time()
        self.optimizer.step()
        step_time = time.time() - step_start

        print(f"  [Model Opt] forward: {forward_time:.4f}s, zero_grad: {zero_grad_time:.4f}s, backward: {backward_time:.4f}s, step: {step_time:.4f}s")
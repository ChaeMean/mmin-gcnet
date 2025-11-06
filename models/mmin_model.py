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

        ## Params for GCNet+++
        parser.add_argument('--base_model', type=str, default='LSTM', choices=['LSTM', 'GRU'],
                            help='base recurrent model, must be one of LSTM/GRU')
        parser.add_argument('--hidden_size', type=int, default=128, 
                            help='hidden size for GCNet LSTM base model') # <<-- 이 줄이 빠졌을 가능성이 높습니다. 추가해주세요.
        parser.add_argument('--time_attn', action='store_true', default=False,
                            help='whether to use nodal attention in graph model: Equation 4,5,6 in Paper')
        parser.add_argument('--windowp', type=int, default=6,
                            help='context window size for constructing edges in graph model for past utterances, -1: fully connect')
        parser.add_argument('--windowf', type=int, default=6,
                            help='context window size for constructing edges in graph model for future utterances, -1: fully connect')
        parser.add_argument('--graph_hidden', type=int, default=128, help='hidden size for GCNet Graph')
        parser.add_argument('--n_speakers', type=int, default=1, help='number of speakers [defined by args.dataset]')
        parser.add_argument('--graph_type', type=str, default='temporal', help='graph type (temporal or full)')
        return parser

    def __init__(self, opt):
        """Initialize the LSTM autoencoder class
        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        super().__init__(opt)
        # our expriment is on 10 fold setting, teacher is on 5 fold setting, the train set should match
        self.loss_names = ['CE', 'mse', 'cycle', 'gcnet_recon']
        self.model_names = ['A', 'V', 'L', 'C', 'AE', 'AE_cycle', 'F_mmin'] # name of each layer
        self.model_names_gcnet = ['graph_model', 'graph_net', 'match_model']
        cls_layers = list(map(lambda x: int(x), opt.cls_layers.split(',')))

        # acoustic model
        #############################
        # self.netA = LSTMEncoder(opt.input_dim_a, opt.embd_size_a, embd_method=opt.embd_method_a)
        self.netA = FcClassifier(opt.input_dim_a, cls_layers, output_dim=opt.embd_size_a, dropout=opt.dropout_rate, use_bn=opt.bn)
        #############################

        # lexical model
        #############################
        # self.netL = TextCNN(opt.input_dim_l, opt.embd_size_l)
        self.netL = FcClassifier(opt.input_dim_l, cls_layers, output_dim=opt.embd_size_l, dropout=opt.dropout_rate, use_bn=opt.bn)
        #############################

        # visual model
        #############################
        # self.netV = LSTMEncoder(opt.input_dim_v, opt.embd_size_v, embd_method=opt.embd_method_v)
        self.netV = FcClassifier(opt.input_dim_v, cls_layers, output_dim=opt.embd_size_v, dropout=opt.dropout_rate, use_bn=opt.bn)
        #############################

        # AE model
        AE_layers = list(map(lambda x: int(x), opt.AE_layers.split(',')))
        AE_input_dim = opt.embd_size_a + opt.embd_size_v + opt.embd_size_l
        self.netAE = ResidualAE(AE_layers, opt.n_blocks, AE_input_dim, dropout=0, use_bn=False)
        self.netAE_cycle = ResidualAE(AE_layers, opt.n_blocks, AE_input_dim, dropout=0, use_bn=False)
        cls_input_size = AE_layers[-1] * opt.n_blocks

        self.graph_model = GraphModel(base_model='LSTM', adim=opt.embd_size_a, tdim=opt.embd_size_l, vdim=opt.embd_size_v,
                                D_e=opt.hidden_size, graph_hidden_size=opt.graph_hidden,
                                n_speakers=1, window_past=-1, window_future=-1, n_classes=1,
                                dropout=opt.dropout_rate, time_attn=True, no_cuda=(self.gpu_ids is None))
        self.graph_net = GraphNetwork(opt.embd_size_l, opt.embd_size_v, opt.embd_size_a, opt.hidden_size)
        self.match_model = MatchingAttention(opt.hidden_size * 3, opt.hidden_size,  att_type='general2')

        # 3개 모달리티 임베딩을 합쳐 MMIN의 latent를 생성
        mmin_input_dim = opt.embd_size_a + opt.embd_size_l + opt.embd_size_v
        mmin_fusion_dim = opt.hidden_size # 예시 차원 (GCNet과 맞춤)
        self.netF_mmin = FcEncoder(mmin_input_dim, cls_layers, opt.dropout_rate)

        # MMIN 융합 결과 + GCNet 융합 결과를 합친 차원
        final_fusion_dim = mmin_fusion_dim + opt.hidden_size # (GCNet의 graph_net 출력 차원)
        
        self.netC = FcClassifier(final_fusion_dim, cls_layers, opt.output_dim, dropout=opt.dropout_rate)
        
        self.graph_model.to(self.device)
        self.graph_net.to(self.device)
        self.match_model.to(self.device)

        if self.isTrain:
            self.load_pretrained_encoder(opt)
            #############################
            dataset = opt.dataset_mode.split('_')[0]
            if dataset in ['cmumosi', 'cmumosei']:   self.criterion_ce = torch.nn.MSELoss()
            if dataset in ['boxoflies', 'iemocapfour', 'iemocapsix']: self.criterion_ce = torch.nn.CrossEntropyLoss()
            
            #############################
            self.criterion_mse = torch.nn.MSELoss()
            self.criterion_recon_gcnet = MaskedReconLoss()

            paremeters = [{'params': getattr(self, 'net'+net).parameters()} for net in self.model_names]

            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            paremeters += [{'params': getattr(self, net).parameters()} for net in self.model_names_gcnet]
            
            self.optimizer = torch.optim.Adam(paremeters, lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer)
            self.output_dim = opt.output_dim
            self.ce_weight = opt.ce_weight
            self.mse_weight = opt.mse_weight
            self.cycle_weight = opt.cycle_weight
            self.recon_weight = opt.recon_weight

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
        """
        Unpack input data from the dataloader and perform necessary pre-processing steps.
        Parameters:
            input (dict): include the data itself and its metadata information.
        """
        acoustic = input['A_feat'].float().to(self.device) # [256, 512]
        lexical = input['L_feat'].float().to(self.device)  # [256, 1024]
        visual = input['V_feat'].float().to(self.device)   # [256, 1024]
        self.label = input['label'].to(self.device)    # [256]
        self.missing_index = input['missing_index'].long().to(self.device) # [256, 3]
        # A modality
        #############################################
        self.A_miss_index = self.missing_index[:, 0].unsqueeze(1) # [256, 1]
        self.A_miss = acoustic * self.A_miss_index
        self.A_reverse = acoustic * -1 * (self.A_miss_index - 1)
        # L modality
        self.L_miss_index = self.missing_index[:, 2].unsqueeze(1)
        self.L_miss = lexical * self.L_miss_index
        self.L_reverse = lexical * -1 * (self.L_miss_index - 1)
        # V modality
        self.V_miss_index = self.missing_index[:, 1].unsqueeze(1)
        self.V_miss = visual * self.V_miss_index
        self.V_reverse = visual * -1 * (self.V_miss_index - 1)
        #############################################



    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        # get utt level representattion
        ###############################################
        self.feat_A_miss, _ = self.netA(self.A_miss)
        self.feat_L_miss, _ = self.netL(self.L_miss)
        self.feat_V_miss, _ = self.netV(self.V_miss)
        # self.feat_A_miss = self.netA(self.A_miss)
        # self.feat_L_miss = self.netL(self.L_miss)
        # self.feat_V_miss = self.netV(self.V_miss)
        ###############################################
        # fusion miss
        self.feat_fusion_miss = torch.cat([self.feat_A_miss, self.feat_L_miss, self.feat_V_miss], dim=-1)
        # calc reconstruction of teacher's output
        self.recon_fusion, self.latent = self.netAE(self.feat_fusion_miss)
        self.recon_cycle, self.latent_cycle = self.netAE_cycle(self.recon_fusion)

        # MMIN 경로 - 최종 Latent (netC 입력용)
        # feat_fusion_miss를 사용하거나, 초기 임베딩을 다시 cat합니다.
        latent_mmin_input = torch.cat([self.feat_A_miss, self.feat_L_miss, self.feat_V_miss], dim=-1)
        latent_mmin = self.netF_mmin(latent_mmin_input)

        # GCNet 경로 (netC 입력용 + GCNet 손실 계산용)
        adj, adj_self = batch_graphify(self.feat_L_miss, self.feat_V_miss, self.feat_A_miss, self.opt)
        self.graph_out = self.graph_model(self.feat_L_miss, self.feat_V_miss, self.feat_A_miss, adj, adj_self)
        
        # GCNet Hidden 벡터 (netC 입력용)
        hidden_gcnet = self.graph_net(self.graph_out, adj_self)
        
        # GCNet 재구성 (GCNet 손실 계산용)
        self.recon_l, self.recon_v, self.recon_a = self.match_model(self.graph_out)

        # 최종 융합 및 예측
        # MMIN Latent와 GCNet Hidden을 concat
        final_fusion = torch.cat([latent_mmin, hidden_gcnet], dim=-1)
        
        # 융합된 벡터를 netC에 입력
        self.logits, _ = self.netC(final_fusion)

        self.logits = self.logits.squeeze()
        self.pred = self.logits
        self.loss_recon = torch.zeros(1)
        #############################
        # for training 
        if self.isTrain:
            with torch.no_grad():
                ###############################################
                # self.T_embd_A = self.pretrained_encoder.netA(self.A_reverse)
                # self.T_embd_L = self.pretrained_encoder.netL(self.L_reverse)
                # self.T_embd_V = self.pretrained_encoder.netV(self.V_reverse)
                self.T_embd_A, _ = self.pretrained_encoder.netA(self.A_reverse)
                self.T_embd_L, _ = self.pretrained_encoder.netL(self.L_reverse)
                self.T_embd_V, _ = self.pretrained_encoder.netV(self.V_reverse)
                ###############################################
                self.T_embds = torch.cat([self.T_embd_A, self.T_embd_L, self.T_embd_V], dim=-1)

                # [신규] GCNet 손실 계산을 위해 T_embds를 분리 보관 (선택적)
                self.T_L_reverse = self.T_embd_L
                self.T_V_reverse = self.T_embd_V
                self.T_A_reverse = self.T_embd_A
        
    def backward(self):
        """Calculate the loss for back propagation"""
        self.loss_CE = self.ce_weight * self.criterion_ce(self.logits, self.label)
        self.loss_mse = self.mse_weight * self.criterion_mse(self.T_embds, self.recon_fusion)
        self.loss_cycle = self.cycle_weight * self.criterion_mse(self.feat_fusion_miss.detach(), self.recon_cycle)
        self.loss_gcnet_recon = self.recon_weight * self.criterion_recon_gcnet(
            self.recon_l, self.T_L_reverse,
            self.recon_v, self.T_V_reverse,
            self.recon_a, self.T_A_reverse
        )

        loss = self.loss_CE + self.loss_mse + self.loss_cycle + self.loss_gcnet_recon
        loss.backward()
        for model in self.model_names:
            torch.nn.utils.clip_grad_norm_(getattr(self, 'net'+model).parameters(), 5)
        for model in self.model_names_gcnet: # GCNet 모듈 추가
            torch.nn.utils.clip_grad_norm_(getattr(self, model).parameters(), 5)
        torch.nn.utils.clip_grad_norm_(self.netF_mmin.parameters(), 5) # F_mmin 모듈 추가
            
    def optimize_parameters(self, epoch):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        # forward
        self.forward()   
        # backward
        self.optimizer.zero_grad()  
        self.backward()            
        self.optimizer.step() 

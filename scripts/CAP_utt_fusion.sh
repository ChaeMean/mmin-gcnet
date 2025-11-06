#utt
set -e
modality=$1
run_idx=$2
gpu=$3


for i in `seq 1 1 1`;
do

cmd="python train_baseline.py --dataset_mode=cmumosi_multimodal
--model=utt_fusion --gpu_ids=0 --modality='AVL' 
--log_dir=./logs --checkpoints_dir=./checkpoints 
--print_freq=10 
--input_dim_a=512 --embd_size_a=128 
--input_dim_v=1024 --embd_size_v=128 
--input_dim_l=1024 --embd_size_l=128 
--cls_layers=128,128 --dropout_rate=0.3 
--niter=10 --niter_decay=10 --beta1=0.9 --init_type kaiming 
--batch_size=16 --lr=2e-4
--output_dim=1 --run_idx=$run_idx
--name=mosi_utt_fusion --suffix={modality}_run{run_idx} 
--has_test --cvNo=$i"


echo "\n-------------------------------------------------------------------------------------"
echo "Execute command: $cmd"
echo "-------------------------------------------------------------------------------------\n"
echo $cmd | sh

done
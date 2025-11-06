#mmin
set -e
run_idx=$1
gpu=$2

for i in `seq 1 1 1`;
do

cmd="python3 train_miss.py  --mask_rate=0.2 --dataset_mode=cmumosi_miss --model=mmin \
--log_dir=./logs --checkpoints_dir=./checkpoints --gpu_ids=$gpu \
--input_dim_a=512 --norm_method=trn --embd_size_a=128 --embd_method_a=maxpool \
--input_dim_v=1024 --embd_size_v=128  --embd_method_v=maxpool \
--input_dim_l=1024 --embd_size_l=128 \
--pretrained_path='checkpoints/mosi_utt_fusion_AVL_run9' \
--ce_weight=1.0 --mse_weight=4.0 --cycle_weight=2.0 --recon_weight=2.0 \
--output_dim=1 --cls_layers=128,128 --dropout_rate=0.5 \
--AE_layers=256,128,64 --n_blocks=5 \
--output_dim=1 --cls_layers=128,128 --dropout_rate=0.5 \
--niter=30 --niter_decay=30 --verbose --print_freq=10 \
--batch_size=16 --lr=2e-6 --run_idx=$run_idx --weight_decay=1e-5 \
--name=mmin_gcnet --suffix=run{run_idx} --has_test \
--hidden_size=128 --graph_hidden=128 --time_attn \
--base_model=LSTM \
--cvNo=$i"

echo "\n-------------------------------------------------------------------------------------"
echo "Execute command: $cmd"
echo "-------------------------------------------------------------------------------------\n"
echo $cmd | sh

done
#mmin
set -e
run_idx=$1
gpu=$2

for i in `seq 1 1 1`;
do

cmd="python3 train_miss.py --dataset_mode=multimodal --model=mmin \
--log_dir=./logs --checkpoints_dir=./checkpoints --gpu_ids=$gpu \
--A_type=covarep --input_dim_a=5 --norm_method=trn --embd_size_a=128 --embd_method_a=maxpool \
--V_type=facet --input_dim_v=20 --embd_size_v=128  --embd_method_v=maxpool \
--L_type=bert --input_dim_l=768 --embd_size_l=256 \
--pretrained_path='checkpoints/mosi_utt_fusion_AVL_run4' \
--ce_weight=1.0 --mse_weight=4.0 --cycle_weight=3.0 --recon_weight=3.0 \
--output_dim=1 --cls_layers=128,128 --dropout_rate=0.5 \
--AE_layers=256,128,64 --n_blocks=5 --corpus=MOSI \
--output_dim=1 --cls_layers=128,128 --dropout_rate=0.5 \
--niter=10 --niter_decay=30 --verbose --print_freq=10 --in_mem \
--batch_size=16 --lr=2e-6 --run_idx=$run_idx --weight_decay=1e-5 \
--name=mmin_gcnet --suffix=run{run_idx} --has_test \
--hidden=128 --graph_hidden=128 --time_attn \
--use_conversation_loader --base_model=LSTM \
--cvNo=$i"

echo "\n-------------------------------------------------------------------------------------"
echo "Execute command: $cmd"
echo "-------------------------------------------------------------------------------------\n"
echo $cmd | sh

done
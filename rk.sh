seed=1
batch=64
distiller=mlkd-nobeta

device='0'
weight=2
temp=4
beta=4

# nohup python3 tools/train.py --cfg /root/mlkd/configs/imagenet/r34_r18/dkd.yaml --seed $seed --device $device \
#                 --batch $batch --temp $temp --weight $weight --beta $beta 2>&1 | tee > ${distiller}-rkloss_${exp}-w${weight}-t${temp}-b${beta}.txt &


# for file in configs/cifar100/$distiller/*; do
# # for beta in 0.1 0.5 1 2 3 4 5 6 7 8; do
# # for temp in 0.1 0.5 1 2 4 6 8; do
# # for weight in 0.1 0.5 0.9 2 3 4 5 6; do

#         exp=($(echo "$file" | cut -d "/" -f 4-))
#         exp=($(echo "$exp" | cut -d "." -f -1))

#         # parallel
#         # file=/root/mlkd/configs/cifar100/kd/wrn_40_2_wrn_40_1.yaml
#         # exp=wrn402-wrn401
#         nohup python3 tools/train.py --cfg $file --seed $seed --device $device \
#                 --batch $batch --temp $temp --weight $weight --beta $beta 2>&1 | tee > ${distiller}top50-rkloss_${exp}-w${weight}-t${temp}-b${beta}.txt &

# done

for file in configs/cifar100/diff_structure/*; do

        exp=($(echo "$file" | cut -d "/" -f 4-))
        exp=($(echo "$exp" | cut -d "." -f -1))
        
        # one-by-one
        # nohup python3 tools/train_ours.py --cfg $file --seed $seed --device $device \
        #         --batch $batch --temp $temp --weight $weight 2>&1 | tee > ${distiller}-rkloss_${exp}-batch${batch}.txt

        # parallel
        nohup python3 tools/train_ours.py --cfg $file --seed $seed --device $device \
                --batch $batch --temp $temp --weight $weight --beta $beta 2>&1 | tee > ${distiller}-rkloss_${exp}-w${weight}-t${temp}-b${beta}-s${seed}.txt &
done

device='0'
weight=2
temp=4
beta=4

for file in configs/cifar100/same_structure/*; do

        exp=($(echo "$file" | cut -d "/" -f 4-))
        exp=($(echo "$exp" | cut -d "." -f -1))
        
        # one-by-one
        # nohup python3 tools/train_ours.py --cfg $file --seed $seed --device $device \
        #         --batch $batch --temp $temp --weight $weight 2>&1 | tee > ${distiller}-rkloss_${exp}-batch${batch}.txt

        # parallel
        nohup python3 tools/train_ours.py --cfg $file --seed $seed --device $device \
                --batch $batch --temp $temp --weight $weight --beta $beta 2>&1 | tee > ${distiller}-rkloss_${exp}-w${weight}-t${temp}-b${beta}-s${seed}.txt &
done

#!/bin/bash

# --------------------------
# Configuration
# --------------------------
SCRIPT_PATH="/petrobr/parceirosbr/home/joao.frare/workspace/spfm/Seismic-Byol/dev-seismic-byol/imagenet/imagenetFinetuning.py"
WORKSPACE="/petrobr/parceirosbr/home/joao.frare/workspace"
export SIF="/petrobr/parceirosbr/spfm/singularity/arm64/deeprock/ngc/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif"

repetition=(0 1 2)
finetune_dataset=(seam_ai_N f3_N)
protocol=(linear_readout full_finetuning)
version=(traditional modern)
level=(9 7 6 3)
red_mode=taxonomic

for l in "${level[@]}"; do
    if [ "${level}" -eq 9 ]; then
        num_classes=477
    elif [ "${level}" -eq 7 ]; then
        num_classes=200
    elif [ "${level}" -eq 6 ]; then
        num_classes=80
    else
        num_classes=9
    fi

for v in "${version[@]}"; do
    for r in "${repetition[@]}"; do
        for d in "${finetune_dataset[@]}"; do
            for p in "${protocol[@]}"; do

                if [ "${p}" = 'full_finetuning' ]; then
                    freeze='full_finetuning'
                    head='deeplab'

                else 
                    freeze='full_freeze'
                    head='linear'

                fi

                    FLAGS="--reduction_mode ${red_mode} --top_down --level ${l} --num_classes ${num_classes} --version ${v} --backbone_freeze ${freeze} --pred_head ${head} --finetune_dataset ${d} --repetition ${r} --eval"
                    root=/petrobr/parceirosbr/home/joao.frare/workspace/spfm/Seismic-Byol/dev-seismic-byol/imagenet/jobs_out/imagenetFinetune/finetune_${d}/${red_mode}/${l}/repetition_${r}
                    mkdir -p "${root}"

        sbatch <<EOT
#!/bin/bash

#SBATCH --job-name=${red_mode}_l${l}_d${d}_p${p}_v${v}_r${r}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1       
#SBATCH --partition=ict-gh200
#SBATCH --account=spfm
#SBATCH --time=01:30:00
#SBATCH --output=${root}/${l}_${d}_${p}_${v}_${r}_%j.out
#SBATCH --error=${root}/${l}_${d}_${p}_${v}_${r}_%j.err

cd "\$SLURM_SUBMIT_DIR"

echo "=== Informações do Job ==="
echo "ID do Job: \$SLURM_JOB_ID"
echo "Nós alocados: \$SLURM_JOB_NODELIST"
echo "Flags utilizadas: $FLAGS"
echo "Data de início: \$(date)"
echo "=========================="

nvidia-smi

singularity exec --nv \
    --bind "$WORKSPACE":"$WORKSPACE" \
    --bind /petrobr/parceirosbr/home/vinicius.soares/workspace:/petrobr/parceirosbr/home/vinicius.soares/workspace \
    --bind /petrobr/parceirosbr/spfm:/petrobr/parceirosbr/spfm\
    "$SIF" \
    bash -c "
        export PYTHONPATH=/petrobr/parceirosbr/home/joao.frare/workspace/spfm/Seismic-Byol/Minerva-dev:\$PYTHONPATH
        python3 $SCRIPT_PATH $FLAGS
    "
EOT
        done
    done
done
done
done 
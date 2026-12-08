#!/bin/bash
#SBATCH --job-name=fmc_densenet_pipeline
#SBATCH --output=logs/densenet_job_%j.out
#SBATCH --error=logs/densenet_job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --partition=defq

# Create log directory if it does not exist
mkdir -p logs

# Environment setup & Diagnostics
echo "==================== Setup Environment ===================="
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $SLURM_NODELIST"
echo "Starting at: $(date)"
# Capture start timestamp
START_TIME=$(date +%s)

# Verify GPU Driver allocation
srun nvidia-smi

# Define Container Path
CONTAINER="/shared/workspace/w170axw/FM_UIA_ENV.sif"

echo "==================== Step 1: Training Multi-Task Model ===================="
srun apptainer exec --nv --bind /shared:/shared "$CONTAINER" python3 densenet_train.py

# Capture end timestamp and calculate total traintime
END_TIME=$(date +%s)
ELAPSED_SEC=$((END_TIME - START_TIME))
ELAPSED_MIN=$((ELAPSED_SEC / 60))
ELAPSED_HRS=$((ELAPSED_MIN / 60))
REMAINING_MIN=$((ELAPSED_MIN % 60))

echo "Total Training Time: ${ELAPSED_HRS} hours, ${REMAINING_MIN} minutes (${ELAPSED_SEC} seconds)"

echo "==================== Step 2: Running Model Inference ===================="
srun apptainer exec --nv --bind /shared:/shared "$CONTAINER" python3 densenet_model.py

echo "==================== Step 3: Evaluating Model Performance ===================="
srun apptainer exec --nv --bind /shared:/shared "$CONTAINER" python3 evaluate_latency.py

echo "==================== Step 4: Generating Visualizations ===================="
srun apptainer exec --nv --bind /shared:/shared "$CONTAINER" python3 densenetvisualize.py


echo "==================== Pipeline Complete ===================="
echo "Ending at: $(date)"

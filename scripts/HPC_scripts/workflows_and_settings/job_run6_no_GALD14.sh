#!/bin/bash
#SBATCH --job-name=FragPipe_Run4
#SBATCH --output=fragpipe_%j.log
#SBATCH --error=fragpipe_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# 1. Add FragPipe to PATH
export PATH="~/fragpipe-24.0/bin:$PATH"

#Output folder:
mkdir -p ~/results/LFQ_MBR_IM-MS/run6_results_with_LB

# 2. Execute FragPipe in Headless Mode
fragpipe --headless \
  --workflow ~/LFQ-MBR_IM-MS.workflow \
  --manifest fragpipe-manifest.fp \
  --workdir ~/results/LFQ_MBR_IM-MS/run6_results_with_LB \
  --ram 64 \
  --config-tools-folder ~/fragpipe-24.0/tools \
  --config-diann ~/fragpipe-24.0/tools/diann/1.8.2_beta_8/linux/diann-1.8.1.8 \
  --config-python /usr/local/anaconda3-2024.10-1/bin/python3

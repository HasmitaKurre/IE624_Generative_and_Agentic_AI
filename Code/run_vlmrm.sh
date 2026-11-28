#!/bin/bash

#SBATCH -N 1                      # Number of nodes
#SBATCH --ntasks-per-node=1       # Number of cores per node
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1              # Request all 8 GPUs on DGX  ---- Request 1 GPU (adjust as needed)  --gres=gpu:1  
#SBATCH --mem=48G                 # More memory for large PPO model  --mem=16G  # Memory allocation (adjust for your job)
#SBATCH --time=40:00:00           # Longer runtime, Job duration
#SBATCH --partition=l40           # Choose appropriate GPU partition: a40, l40, l40s, dgx, High-power GPU nodes
#SBATCH --output=vlm_l40.%J.out   # Output log file
#SBATCH --error=vlm_l40.%J.err    # Error log file
#SBATCH --job-name=l40_run       # Job name
#SBATCH --qos=l40

source ~/.bashrc
#conda activate py_vlmrm_39

source /home/cccp/23d0385/vlmrm/.venv/bin/activate

# Change to directory with your PPO code
cd /home/cccp/23d0385/vlmrm

export MUJOCO_GL=egl
export WANDB_MODE=offline   # or: export WANDB_API_KEY=<your_key>
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# python test_fps.py --n-envs 2

#vlmrm train "$(cat cartpole.yaml)"
#python src/vlmrm/cli/eval_on_toy_rl_env.py "$(cat eval_cartpole.yaml)"

#vlmrm train "$(cat mountaincarcont.yaml)"
#python src/vlmrm/cli/eval_on_toy_rl_env.py "$(cat eval_mountaincarcont.yaml)"

vlmrm train "$(cat humanoid.yaml)"

# tensorboard --logdir /home/cccp/23d0385/vlmrm/runs/humanoid_kneeling/Humanoid_CLIP_2026-11-16_11-30-39_f00d973d --port 6006
# sacct -j 371634 --format=JobID,JobName,State,Elapsed,Timelimit,Start,End,MaxRSS,ExitCode

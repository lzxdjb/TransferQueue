mlx worker launch --usergroup=mlsys1 --resourcetype=arnold --type=NVIDIA-H20 --gpu 8 --cpu 128 --memory 1280 --cluster cloudnative-hl -- bash /opt/tiger/alpha-seed/run_vlm_m8_2b5_fsdp_ppo_sync.sh

mlx worker quota --usergroup=mlsys1



mlx worker launch --usergroup=mlsys1 --resourcetype=arnold --type=NVIDIA-H20 --gpu 2 --cpu 128 --memory 1280 --cluster cloudnative-hl -- bash /opt/tiger/alpha-seed/run_vlm_m8_2b5_fsdp_ppo_sync.sh

du -h /var/log/ | sort -hr | head -10
du -h --max-depth=1 / 2>/dev/null | sort -hr | head -20

du -sh * | sort -hr
du -sh /* 2>/dev/null | sort -hr
du -sh /tmp /var/log /home /opt /usr 2>/dev/null | sort -hr



rm -rf /tmp/

pip install "ray[default]>=2.41.0"
pip install "ray[default]" debugpy
pip install protobuf==3.20.3


git push -u origin your-branch-name

import torch
torch.cuda.is_available()
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}')"


pkill -f "vscode-server"
pkill -f "code-server"
rm -rf ~/.vscode-server/

torchrun --nproc_per_node=8 matrix.py

nohup torchrun --nproc_per_node=8 matrix.py > output.log 2>&1 &
watch -n 1 nvidia-smi
pkill -f matrix.py

python3 -c "import mono_rl; print(mono_rl.__file__)"
/opt/tiger/seed/mono_rl/mono_rl/__init__.py
export HYDRA_FULL_ERROR=1



export http_proxy=http://sys-proxy-rd-relay.byted.org:3128
export https_proxy=http://sys-proxy-rd-relay.byted.org:8118
export no_proxy=.byted.org
export HF_ENDPOINT=http://huggingface-proxy-sg.byted.org
huggingface-cli download gpt2 --local-dir ./models/gpt2
huggingface-cli download Qwen/Qwen2-0.5B --local-dir ./models/Qwen2-0.5B
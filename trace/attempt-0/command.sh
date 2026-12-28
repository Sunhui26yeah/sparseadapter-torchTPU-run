# TPU VM, cwd: ~/sparseadapter
python3.12 -m venv venv; . venv/bin/activate; pip install -q -U pip
pip install torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
python -c 'import torch, torch_tpu; print(torch.__version__); x=torch.ones(3,3,device="tpu"); print((x@x).cpu(), x.device); print(torch.accelerator.current_accelerator())'

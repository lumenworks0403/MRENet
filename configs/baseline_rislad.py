# Controlled GroundingDINO + FPN baseline on RIS-LAD (Table 4 Configuration A).
# Uses identical training schedule and hyperparameters to mrenet_rislad.py (Section 4.2.1 & 4.4).
_base_ = "b0_rislad.py"
use_sped = False
use_mcpe = False
use_rca = False
use_dn = False
mask_aux_layers = True
batch_size = 4
grad_accum = 1
epochs = 50
lr_drop = 30
hflip = 0.0
lr = 1e-4
lr_backbone = 1e-5
weight_decay = 1e-4
postprocess = dict(mode="top1")
output_dir = "work_dirs/baseline_rislad"

# tutorial: https://github.com/princeton-vl/RAFT-Stereo?
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
RAFT_DIR = ROOT / 'third_party/RAFT-Stereo'
CHECKPOINT = RAFT_DIR / 'models/raftstereo-sceneflow.pth'

sys.path.insert(0, str(RAFT_DIR))
from core.raft_stereo import RAFTStereo
from core.utils.utils import InputPadder

# Plan:
# 1. RAFT

def load_model(device):
    # TODO 1: Configure the original RAFT-Stereo architecture
    args = SimpleNamespace(
        hidden_dims=[128, 128, 128],
        corr_implementation='reg',
        shared_backbone=False,
        corr_levels=4,
        corr_radius=4,
        n_downsample=2,
        context_norm='batch',
        slow_fast_gru=False,
        n_gru_layers=3,
        mixed_precision=False
    )

    # TODO 2: Create model and load official pretrained weights
    model = RAFTStereo(args)
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)

    # TODO 3: Remove DataParallel prefix if present
    state = {key.removeprefix('module.'): value
             for key, value in state.items()}
    model.load_state_dict(state, strict=True)

    # TODO 4: Move to selected device and enable inference mode
    return model.to(device).eval()


def prepare_image(path, device):
    # TODO 1: Read the original color image
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)

    # TODO 2: Convert BGR to RGB and HWC to BCHW
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image).permute(2, 0, 1)
    return tensor.unsqueeze(0).float().to(device)


def predict_disparity(model, left, right, device, iterations=32):
    # TODO 1: Pad both images to dimensions divisible by 32
    padder = InputPadder(left.shape, divis_by=32)
    left, right = padder.pad(left, right)

    # TODO 2: Run pretrained network and measure forward-pass time
    if device == 'mps':
        torch.mps.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        _, flow = model(left, right, iters=iterations, test_mode=True)
    if device == 'mps':
        torch.mps.synchronize()
    runtime = time.perf_counter() - start

    # TODO 3: Remove padding and convert horizontal flow to disparity
    disparity = -padder.unpad(flow)[0, 0].cpu().numpy()
    return disparity, runtime
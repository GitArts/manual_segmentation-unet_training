# U-Net weights

`unet_best.pt` (13 MB): sky / cloud segmentation of 64×64 RGB fisheye images, for the SKIPP'D and Riga cameras.
The scripts in `paper/` use this checkpoint and expect it at `output/checkpoints_seq_riga_ft/unet_best.pt`:
copy it there before running them.

## Architecture

`UNet64` in [`unet_model.py`](../unet_model.py), `in_channels=3`, `num_classes=3`, `base=32`; 3,333,187 trainable parameters.

One **DoubleConv** = 2 × (3×3 convolution, padding 1, no bias → batch norm → ReLU).

| Stage | Operation | Output (channels × H × W) |
|---|---|---|
| Input | RGB, values 0–1 | 3 × 64 × 64 |
| enc1 | DoubleConv | 32 × 64 × 64 |
| enc2 | 2×2 max pool, DoubleConv | 64 × 32 × 32 |
| enc3 | 2×2 max pool, DoubleConv | 128 × 16 × 16 |
| enc4 | 2×2 max pool, DoubleConv | 256 × 8 × 8 |
| bottleneck | 2×2 max pool, DoubleConv | 256 × 4 × 4 |
| dec4 | 2×2 transposed conv, concat enc4, DoubleConv | 128 × 8 × 8 |
| dec3 | 2×2 transposed conv, concat enc3, DoubleConv | 64 × 16 × 16 |
| dec2 | 2×2 transposed conv, concat enc2, DoubleConv | 32 × 32 × 32 |
| dec1 | 2×2 transposed conv, concat enc1, DoubleConv | 32 × 64 × 64 |
| Output | 1×1 convolution (logits) | 3 × 64 × 64 |

Classes: `0` void (outside the fisheye disk), `1` sky, `2` cloud. Clear sun counts as sky, clouded sun as cloud.
Void is not learned reliably: ignore pixels outside the disk.

## Load and run

Run from the repository root. Needs `torch`, `numpy` and `Pillow`.

```python
import numpy as np
import torch
from PIL import Image

from unet_model import UNet64

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("weights/unet_best.pt", map_location=device, weights_only=True)
model = UNet64(in_channels=3, num_classes=ckpt["num_classes"], base=ckpt["base_ch"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

rgb = np.array(Image.open("image.png").convert("RGB").resize((64, 64), Image.Resampling.LANCZOS))
x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
with torch.no_grad():
    logits = model(x)

labels = logits.argmax(dim=1)[0].cpu().numpy()             # 64x64, values 0 / 1 / 2
p_cloud = logits.softmax(dim=1)[0, 2].cpu().numpy()        # 64x64, P(cloud) from 0 to 1
```

Or with the helper, which also handles resizing and masks the SKIPP'D disk:

```python
from unet_infer import SegPredictor

predictor = SegPredictor.from_checkpoint("weights/unet_best.pt")
labels = predictor.predict_rgb(rgb)        # same height and width as the input
probs = predictor.predict_soft_rgb(rgb)    # (H, W, 3)
```

`predict_rgb` always uses the SKIPP'D disk. For Riga, use `predict_soft_rgb(rgb, skippd_disk=False)` and mask the disk yourself.

The images must be cropped to the fisheye circle like the training images. Disk centre (row, column) at 64×64:
SKIPP'D (29, 30), radius 29 px; Riga (31.5, 31.5), radius about 30 px. The results below score pixels within 29 px (26 px where the labels stop there).

## Training

Trained on hand-corrected SKIPP'D masks, then fine-tuned with Riga images added. Loss: cross-entropy + Dice.
The fine-tuning scripts, images and masks are not in this repository.

## Results, and a warning

Pixels inside the disk, `Seg_dataset` test split:

| Camera | Images | Cloud IoU | Sky IoU | Accuracy |
|---|---|---|---|---|
| SKIPP'D | 278 | 0.914 | 0.942 | 0.964 |
| Riga | 98 | 0.905 | 0.906 | 0.950 |

**These numbers are too optimistic.** `Seg_dataset` was split after this model was trained, so 238 of the 376 test
images (140 SKIPP'D, all 98 Riga) were also in its fine-tuning data. Do not report them as held-out results.

A second model with the same architecture (not in this repository) was trained on the training split only.
On the same test images its cloud IoU is 0.805 (SKIPP'D) and 0.839 (Riga).

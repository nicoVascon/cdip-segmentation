"""Domain Translators (DT) for SAM 2: JPEG AI luma latent -> output of Hiera's ``patch_embed``.

SAM 2 resizes every input to 1024 x 1024, so the DT must produce the fixed ``patch_embed`` output, 256 x 256 x 144,
channels-last. It up-samples with Learnable UpSampling blocks (LUB = bicubic resize + 3x3 conv).

``arch_idx`` 0: baseline DT (BN -> LUB -> BN -> ReLU -> LUB -> BN -> ReLU); ``arch_idx`` 1: ProMIC DT (LRB -> BN -> LUB ->
BN -> LUB -> BN). Both have intermediate channels (in + out) / 2; ``arch_idx`` 2 / 3 are the same DTs with intermediate
channels = ``out_channels``. The attribute names are those of the trained checkpoints: keep them.
"""
import torch
from torch import nn


class LRB(nn.Module):
    """Lightweight Residual Block: 1x1 conv + ReLU + residual connection."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x_in):
        x = self.conv(x_in)
        x = self.relu(x)
        x = x + x_in
        return x


class LearnableUpsample(nn.Module):
    """LUB: bicubic up-sampling to ``output_size`` (height, width) followed by a 3x3 convolution."""

    def __init__(self, in_channels, out_channels, output_size):
        super().__init__()
        self.upsample = nn.Upsample(size=output_size, mode='bicubic')
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        return x


class DomainTranslator(nn.Module):
    """Maps a latent (N, ``in_channels``, H, W) of spatial size ``input_size`` to (N, ``output_size``, ``out_channels``),
    channels-last, through two LUB stages; the first one goes half-way in size and channels."""

    def __init__(self,
                 in_channels=160,
                 out_channels=256,
                 input_size=(480, 640),
                 output_size=(1024, 1024),
                 arch_idx=1,
                 weights=""
                 ):
        """
        Args:
            in_channels (int): latent channels (160 for the JPEG AI luma latent).
            out_channels (int): output channels (144 for SAM 2 Hiera-L).
            input_size (tuple): latent height and width (30 x 40 for 480 x 640 images).
            output_size (tuple): output height and width (256 x 256 for SAM 2).
            arch_idx (int): 0 = baseline DT, 1 = ProMIC DT (with LRB); 2 / 3 = the same with intermediate channels
                = ``out_channels``.
            weights (str): optional state dict to load (``strict=False``).
        """
        super().__init__()

        self.cfg_idx = arch_idx
        print(f"DomainTranslator Configuration Index: {self.cfg_idx}")

        # if self.cfg_idx not in (1, 8):  (previous numbering: 8 = baseline)
        #     raise ValueError(f"Invalid configuration index: {self.cfg_idx}. Valid indices are 1 (ProMIC) and 8 (baseline).")
        if self.cfg_idx not in (0, 1, 2, 3):
            raise ValueError(f"Invalid configuration index: {self.cfg_idx}. Valid indices are 0 (baseline), 1 (ProMIC), "
                             "2 and 3 (the same with intermediate channels = out_channels).")
        lrb = self.cfg_idx in (1, 3)
        relu = self.cfg_idx in (0, 2)

        # intermediate_channels = in_channels + ((out_channels - in_channels) // 2)
        if self.cfg_idx in (0, 1):
            intermediate_channels = in_channels + ((out_channels - in_channels) // 2)
        else:
            intermediate_channels = out_channels
        intermediate_size = tuple(i + ((o - i) // 2) for i, o in zip(input_size, output_size))

        # if self.cfg_idx == 1:  # ProMIC DT
        if lrb:  # ProMIC DT
            self.LRB = LRB(in_channels, in_channels)
        self.bn0 = nn.BatchNorm2d(in_channels)
        self.learnableUpsample1 = LearnableUpsample(in_channels, intermediate_channels, output_size=intermediate_size)
        self.bn1 = nn.BatchNorm2d(intermediate_channels)
        # if self.cfg_idx == 8:  # baseline DT
        if relu:  # baseline DT
            self.relu1 = nn.ReLU()
        self.learnableUpsample2 = LearnableUpsample(intermediate_channels, out_channels, output_size=output_size)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # if self.cfg_idx == 8:
        if relu:
            self.relu2 = nn.ReLU()

        if weights != "":
            self.load_state_dict(torch.load(weights, map_location='cpu'), strict=False)

    def forward(self, x):
        # if self.cfg_idx == 1:
        if self.cfg_idx in (1, 3):
            x = self.LRB(x)
            x = self.bn0(x)
            x = self.learnableUpsample1(x)
            x = self.bn1(x)
            x = self.learnableUpsample2(x)
            x = self.bn2(x)
        # elif self.cfg_idx == 8:
        elif self.cfg_idx in (0, 2):
            x = self.bn0(x)
            x = self.learnableUpsample1(x)
            x = self.bn1(x)
            x = self.relu1(x)
            x = self.learnableUpsample2(x)
            x = self.bn2(x)
            x = self.relu2(x)
        return x.permute(0, 2, 3, 1)

    def freeze(self, freeze_until):
        """Freeze the first ``freeze_until`` child modules (-1 = all), in registration order."""
        if freeze_until < -1 or freeze_until >= len(list(self.children())):
            raise ValueError("freeze_until must be a valid index within the range of children layers.")
        if freeze_until == -1:
            freeze_until = len(list(self.children()))
        trainable = False
        for i, layer in enumerate(self.children(), start=1):
            if i > freeze_until:
                trainable = True
            for name, param in layer.named_parameters():
                param.requires_grad = trainable
                print(f"Layer {i} ({name}) {'frozen' if not param.requires_grad else 'trainable'}")

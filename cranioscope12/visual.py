"""Whole-image path with identical checkpoint keys and copied encoder implementation."""
import torch
from torch import nn
from torch.nn import functional as F
from .networks.building_blocks.plain_conv_encoder import PlainConvEncoder


def set_reference_numerics():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "backend_policy": "fp32_cudnn_tf32_v1",
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.UNet = nn.Module()
        self.UNet.encoder = PlainConvEncoder(
            input_channels=1, n_stages=6, features_per_stage=[32, 64, 128, 256, 320, 320],
            conv_op=nn.Conv3d, kernel_sizes=[[1, 3, 3], [1, 3, 3]] + [[3, 3, 3]] * 4,
            strides=[[1, 1, 1], [1, 2, 2], [1, 2, 2]] + [[2, 2, 2]] * 3,
            n_conv_per_stage=[2] * 6, conv_bias=True, norm_op=nn.BatchNorm3d,
            norm_op_kwargs={}, nonlin=nn.ReLU, nonlin_kwargs={"inplace": True}, return_skips=True)
        self.proj1 = nn.Conv3d(320, 256, 1)
        self.proj2 = nn.Conv3d(320, 256, 1)
        self.proj3 = nn.Conv3d(256, 256, 1)


class WholeReferenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = VisualEncoder()
        self.query_tokens_whole = nn.Parameter(torch.zeros(1, 256))
        self.attention_whole = nn.MultiheadAttention(256, 4, dropout=.1, batch_first=True)
        self.vision_projs_whole = nn.Linear(256, 256)
        self.register_buffer("prompt_columns", torch.zeros(256, 12))

    def image_features(self, image):
        vis = self.visual_encoder
        skips = vis.UNet.encoder(image)
        features = [vis.proj1(skips[-1]), vis.proj2(skips[-2]), vis.proj3(skips[-3])]
        key = torch.cat([v.flatten(2).transpose(1, 2) for v in features], dim=1)
        query = self.query_tokens_whole.unsqueeze(0).expand(key.shape[0], -1, -1)
        # Preserve need_weights=True default used in the recorded evaluation, avoiding a different fast kernel.
        out, _ = self.attention_whole(query, key, key)
        return F.normalize(self.vision_projs_whole(out.squeeze(1)), dim=-1)

    def forward(self, image):
        return self.image_features(image) @ self.prompt_columns

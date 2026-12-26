"""The same weights in this repository's ACT and in LeRobot's must give the same actions.

Needs LeRobot's source and what its ACT imports; without them the test is skipped:
    pip install torchvision einops && pip install --no-deps lerobot==0.7.1
"""
import importlib.metadata
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from act.model import ACT, Config

try:
    import einops                                                               # noqa: F401
    import torchvision                                                          # noqa: F401
    SOURCE = next(f for f in importlib.metadata.files("lerobot") if f.as_posix().endswith("policies/act/modeling_act.py"))
except (ImportError, StopIteration):
    SOURCE = None

HEAD = """
import math
from collections.abc import Callable
from itertools import chain
import einops, numpy as np, torch, torchvision
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops.misc import FrozenBatchNorm2d
ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE = "action", "environment", "images", "state"
ACTConfig = object
"""


def lerobot(c):
    """LeRobot's network with the sizes of c. Only the classes of the network are run, not the whole package."""
    text, space = SOURCE.read_text(encoding="utf-8"), {}
    exec(compile(HEAD+text[text.index("class ACT(nn.Module)"):], "modeling_act.py", "exec"), space)
    joints = SimpleNamespace(shape=(14,))
    return space["ACT"](SimpleNamespace(
        action_feature=joints, robot_state_feature=joints, env_state_feature=None, image_features={"top": 0}, use_vae=c.cvae,
        dim_model=c.width, latent_dim=c.latent, chunk_size=c.chunk, vision_backbone="resnet18", pretrained_backbone_weights=None,
        replace_final_stride_with_dilation=False, n_heads=c.heads, dropout=c.dropout, dim_feedforward=c.hidden, pre_norm=False,
        feedforward_activation="relu", n_encoder_layers=c.encoder, n_vae_encoder_layers=c.encoder, n_decoder_layers=c.decoder))


def renamed(state, c):
    """LeRobot's weights under this repository's names."""
    names = {"squeeze": "encoder_img_feat_input_proj", "from_joints": "encoder_robot_state_input_proj",
             "from_latent": "encoder_latent_input_proj", "norm": "decoder.norm", "head": "action_head", "eye": "backbone",
             "own_place": "encoder_1d_feature_pos_embed.weight", "query": "decoder_pos_embed.weight"}
    parts = {"attend": "self_attn", "feed.0": "linear1", "feed.3": "linear2", "norm1": "norm1", "norm2": "norm2"}
    names |= {f"encoder.{i}.{a}": f"encoder.layers.{i}.{b}" for i in range(c.encoder) for a, b in parts.items()}
    if c.cvae:
        names |= {f"recognise.{i}.{a}": f"vae_encoder.layers.{i}.{b}" for i in range(c.encoder) for a, b in parts.items()}
        names |= {"summary": "vae_encoder_cls_embed.weight", "see_joints": "vae_encoder_robot_state_input_proj",
                  "see_actions": "vae_encoder_action_input_proj", "to_latent": "vae_encoder_latent_output_proj"}
    parts = {**parts, "own": "self_attn", "cross": "multihead_attn", "norm3": "norm3"}
    del parts["attend"]
    names |= {f"decoder.{i}.{a}": f"decoder.layers.{i}.{b}" for i in range(c.decoder) for a, b in parts.items()}
    out = {}
    for mine, theirs in names.items():
        for key, value in state.items():
            if key == theirs or key.startswith(theirs+"."):
                out[mine+key[len(theirs):]] = value
    return out


@unittest.skipUnless(SOURCE, "LeRobot is not installed")
class LeRobotTest(unittest.TestCase):
    def compare(self, c):
        torch.manual_seed(0)
        mine, other = ACT(c).eval(), lerobot(c).eval()
        trained = lambda net: sum(p.numel() for p in net.parameters() if p.requires_grad)
        self.assertEqual(trained(mine), trained(other))
        state = renamed(other.state_dict(), c)
        own = {"joints_mean", "joints_std", "actions_mean", "actions_std"}
        self.assertEqual(set(mine.state_dict())-set(state), own)
        self.assertEqual(sum(v.numel() for v in state.values()), sum(v.numel() for k, v in other.state_dict().items() if k != "vae_encoder_pos_enc"))
        mine.load_state_dict({k: state[k].reshape(v.shape) if k in state else v for k, v in mine.state_dict().items()})
        image = torch.randint(0, 256, (2, c.height, c.image_width, 3), dtype=torch.uint8)
        joints, actions, skip = torch.randn(2, 14), torch.randn(2, c.chunk, 14), torch.zeros(2, c.chunk, dtype=torch.bool)
        skip[1, c.chunk//2:] = True
        seen = (image.permute(0, 3, 1, 2)/255-mine.colour_mean)/mine.colour_std
        with torch.no_grad():
            near = lambda a, b: self.assertLess(float((a-b).abs().max()), 1e-5)
            near(mine(image, joints)[0], other({"images": [seen], "state": joints})[0])
            other.training = True                                               # uses the actions, but without dropout
            torch.manual_seed(3)
            a, code = mine(image, joints, actions, skip)
            torch.manual_seed(3)
            b, (mean, log) = other({"images": [seen], "state": joints, "action": actions, "action_is_pad": skip})
            near(a, b)
            if c.cvae:
                near(code[0], mean)
                near(code[1], log)

    def test_the_three_settings(self):
        for change in ({}, {"chunk": 10}, {"cvae": False}):
            with self.subTest(change):
                self.compare(replace(Config(), **change))


if __name__ == "__main__":
    unittest.main()

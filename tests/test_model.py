import math
import unittest

import torch

from act.model import ACT, Config, grid
from tests.tools import TINY


def inputs(c, n=2):
    g = torch.Generator().manual_seed(1)
    image = torch.randint(0, 256, (n, c.height, c.image_width, 3), dtype=torch.uint8, generator=g)
    skip = torch.zeros(n, c.chunk, dtype=torch.bool)
    skip[1, c.chunk//2:] = True
    return image, torch.randn(n, 14, generator=g), torch.randn(n, c.chunk, 14, generator=g), skip


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = ACT(TINY).eval()
        self.data = inputs(TINY)

    def test_size(self):
        with torch.device("meta"):
            count = lambda c: sum(p.numel() for p in ACT(c).parameters())
            self.assertEqual(count(Config()), 51_613_582)
            self.assertEqual(count(Config(cvae=False)), 34_232_142)

    def test_acting_uses_a_latent_of_zero(self):
        image, joints, actions, skip = self.data
        self.assertTrue(torch.equal(self.net.act(image, joints), self.net.act(image, joints)))
        a, b = (self.net(image, joints, actions, skip)[0] for _ in range(2))
        self.assertGreater((a-b).abs().max(), 0)                                # in training it is drawn

    def test_steps_after_the_end_do_not_count(self):
        image, joints, actions, skip = self.data
        other = torch.where(skip[..., None], torch.full_like(actions, 7.), actions)
        losses = []
        for x in (actions, other):
            torch.manual_seed(5)
            losses.append(torch.stack(self.net.loss(image, joints, x, skip)))
        self.assertTrue(torch.allclose(*losses))

    def test_loss_is_the_mean_distance_and_the_divergence(self):
        image, joints, actions, skip = self.data
        torch.manual_seed(5)
        with torch.no_grad():
            loss, l1, kl = self.net.loss(image, joints, actions, skip)
            torch.manual_seed(5)
            guess, (mean, log) = self.net(image, joints, actions, skip)
        normal = torch.distributions.Normal
        want = torch.distributions.kl_divergence(normal(mean, (log/2).exp()), normal(0., 1.)).sum(1).mean()
        self.assertAlmostEqual(float(kl), float(want), places=4)
        total = sum(float((guess[b, t]-actions[b, t]).abs().sum()) for b in range(2) for t in range(20) if not skip[b, t])
        self.assertAlmostEqual(float(l1), total/(2*20*14), places=5)
        self.assertAlmostEqual(float(loss), float(l1+10*kl), places=4)

    def test_without_the_cvae_the_demonstrated_actions_are_not_seen(self):
        net = ACT(Config(**{**TINY.__dict__, "cvae": False})).eval()
        image, joints, actions, skip = self.data
        self.assertTrue(torch.equal(net(image, joints, actions, skip)[0], net(image, joints)[0]))
        self.assertEqual(float(net.loss(image, joints, actions, skip)[2]), 0)

    def test_actions_come_out_in_their_own_units(self):
        image, joints = self.data[:2]
        raw = self.net(image, joints)[0]
        self.net.actions_mean += 3
        self.net.actions_std *= 2
        self.assertTrue(torch.allclose(self.net.act(image, joints), raw*2+3))

    def test_positions_of_the_image_tokens(self):
        table = grid(3, 4, 8)
        self.assertEqual(table.shape, (12, 8))
        row, column = 2, 1                                                      # token 2 * 4 + 1
        y, x = (row+1)/3*2*math.pi, (column+1)/4*2*math.pi
        want = [math.sin(y), math.cos(y), math.sin(y/100), math.cos(y/100), math.sin(x), math.cos(x), math.sin(x/100), math.cos(x/100)]
        self.assertTrue(torch.allclose(table[9], torch.tensor(want), atol=1e-6))


if __name__ == "__main__":
    unittest.main()

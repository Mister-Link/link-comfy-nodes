import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


def _upscale(samples, width, height, method, crop):
    return F.interpolate(samples, size=(height, width), mode="nearest")


try:
    import comfy.utils  # noqa: F401
except ImportError:
    comfy = types.ModuleType("comfy")
    comfy.utils = types.ModuleType("comfy.utils")
    comfy.utils.common_upscale = _upscale
    sys.modules.update({"comfy": comfy, "comfy.utils": comfy.utils})

PATH = Path(__file__).parents[1] / "nodes" / "wan" / "scail_masked_latent.py"
SPEC = importlib.util.spec_from_file_location("scail_masked_latent", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeVAE:
    def encode(self, frames):
        self.frames = frames
        t, h, w, _ = frames.shape
        return torch.full((1, 16, (t - 1) // 4 + 1, h // 8, w // 8), 5.0)


class WAN21_SCAIL2:
    class model_sampling:
        @staticmethod
        def noise_scaling(sigma, noise, latent):
            return sigma * noise + (1 - sigma) * latent

    def concat_cond(self, **kwargs):
        return (1 - kwargs["denoise_mask"][:, :1]).repeat(1, 4, 1, 1, 1)


class FakeModel:
    def __init__(self, base=None):
        self.model = base or WAN21_SCAIL2()
        self.patches = {}

    def clone(self):
        return FakeModel(self.model)

    def add_object_patch(self, name, value):
        self.patches[name] = value


def _base(t_lat=6, batch=1):
    return {"samples": torch.zeros(batch, 16, t_lat, 4, 4)}


class SCAILMaskedLatentTest(unittest.TestCase):
    def run_node(self, mask, latent=None, frames=21, **kwargs):
        vae = FakeVAE()
        video = torch.arange(frames).float().view(-1, 1, 1, 1).expand(-1, 32, 32, 3) / 100
        out, actual, _ = MODULE.SCAILMaskedLatent().build(
            FakeModel(), latent or _base(), vae, video, mask, **kwargs
        )
        return out, actual, vae

    def test_frames_map_to_wan_groups(self):
        for frame, group in ((0, 0), (1, 1), (4, 1), (5, 2), (20, 5)):
            mask = torch.zeros(21, 32, 32)
            mask[frame] = 1
            out, actual, _ = self.run_node(mask)
            per_frame = out["noise_mask"][0, 0].amax(dim=(1, 2))
            self.assertEqual(per_frame.nonzero().flatten().tolist(), [group])
            expected = [0] if group == 0 else list(range(group * 4 - 3, group * 4 + 1))
            self.assertEqual(actual.amax(dim=(1, 2)).nonzero().flatten().tolist(), expected)

    def test_area_mask_and_grow(self):
        mask = torch.zeros(1, 32, 32)
        mask[0, 8:16, 8:16] = 1
        out, *_ = self.run_node(mask)
        self.assertEqual(int(out["noise_mask"].sum()), 6)
        out, *_ = self.run_node(mask, grow_mask=1)
        self.assertEqual(int(out["noise_mask"].sum()), 6 * 9)

    def test_masked_frames_are_crossfaded(self):
        mask = torch.zeros(21, 32, 32)
        mask[5:9] = 1
        video = torch.zeros(21, 32, 32, 3)
        video[5:9] = 1.0
        video[9:] = 0.5
        for mode, expected in (("blend neighbours", [0.1, 0.2, 0.3, 0.4]), ("keep source", [1.0] * 4)):
            vae = FakeVAE()
            MODULE.SCAILMaskedLatent().build(
                FakeModel(), _base(), vae, video, mask, masked_frames=mode
            )
            torch.testing.assert_close(vae.frames[5:9, 0, 0, 0], torch.tensor(expected))

    def test_anchor_offset_and_short_source(self):
        latent = _base(batch=2)
        latent["samples"][:, :, :2] = 9.0
        latent["noise_mask"] = torch.ones(1, 1, 6, 4, 4)
        latent["noise_mask"][:, :, :2] = 0
        mask = torch.zeros(30, 32, 32)
        mask[16:21] = 1
        # Chunk covers source frames 16..36 of 30.
        out, _, vae = self.run_node(mask, latent, frames=30, video_frame_offset=37)
        self.assertAlmostEqual(float(vae.frames[8, 0, 0, 0]), 0.24, places=5)
        self.assertEqual(out["noise_mask"][0, 0, :, 0, 0].tolist(), [0, 0, 0, 0, 1, 1])
        self.assertEqual(out["samples"][1, 0, :, 0, 0].tolist(), [9, 9, 5, 5, 5, 5])

    def test_only_leading_history_is_clean(self):
        model = FakeModel()
        patched = MODULE._patch_model(model)
        self.assertEqual(model.patches, {})
        latent, noise = torch.zeros(1, 16, 6, 4, 4), torch.ones(1, 16, 6, 4, 4)
        cases = (
            ([0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]),
            ([0, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0]),
            ([0, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]),
            ([1, 1, 0, 0, 0, 0], [0] * 6),
        )
        for generate, clean in cases:
            mask = torch.tensor(generate).float().view(1, 1, 6, 1, 1).repeat(1, 16, 1, 4, 4)
            flags = patched.patches["concat_cond"](denoise_mask=mask)
            self.assertEqual(flags[0, 0, :, 0, 0].tolist(), clean)
            shown = patched.patches["scale_latent_inpaint"](
                x=None, sigma=torch.tensor([0.75]), noise=noise, latent_image=latent, denoise_mask=mask
            )
            self.assertEqual(shown[0, 0, :, 0, 0].tolist(), [0.0 if c else 0.75 for c in clean])

    def test_partly_masked_frame_is_not_history(self):
        mask = torch.zeros(1, 16, 6, 4, 4)
        mask[..., 0, 0] = 1
        self.assertFalse(MODULE._clean_history(mask).any())

    def test_other_models_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "needs a SCAIL-2 model"):
            MODULE._patch_model(FakeModel(object()))

    def test_decode_restores_kept_pixels(self):
        mask = torch.zeros(21, 32, 32)
        mask[5:15] = 1  # shares a latent group with kept frames 15 and 16
        mask[0, :8, :8] = 1
        out, *_ = self.run_node(mask)
        vae = types.SimpleNamespace(decode=lambda s: torch.full((1, 21, 32, 32, 3), 7.0))
        (images,) = MODULE.SCAILMaskedDecode().decode(out, vae)
        source = torch.arange(21).float().view(-1, 1, 1, 1).expand(-1, 32, 32, 3) / 100
        expected = torch.where(mask[..., None] > 0.5, torch.tensor(7.0), source)
        self.assertTrue(torch.equal(images, expected))
        with self.assertRaisesRegex(ValueError, "no source frames"):
            MODULE.SCAILMaskedDecode().decode(_base(), vae)

    def test_decode_leaves_chunk_anchor_and_padding_to_the_sampler(self):
        latent = _base()
        latent["noise_mask"] = torch.ones(1, 1, 6, 4, 4)
        latent["noise_mask"][:, :, :2] = 0
        out, *_ = self.run_node(torch.zeros(30, 32, 32), latent, frames=30, video_frame_offset=37)
        generated = out[MODULE.KEEP_KEY]["mask"].amax(dim=(1, 2)).nonzero().flatten().tolist()
        self.assertEqual(generated, [0, 1, 2, 3, 4] + list(range(14, 21)))

    def test_mismatched_mask_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "mask has 7 frames"):
            self.run_node(torch.zeros(7, 32, 32))


if __name__ == "__main__":
    unittest.main()

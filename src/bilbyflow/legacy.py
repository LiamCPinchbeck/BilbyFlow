"""
bilbyflow.legacy — mostly for the model that made the original published results (sbi/nflows) inside the v5 package.

The paper's model was trained before the package was restructured. Back then
the flow was built with sbi/nflows and the embedding added the PSD features
after the strain head. The current package builds its flow with zuko and
feeds the PSD features through the head, so the two networks have different
layers and the old weights cannot be loaded into the new classes.


This module adds the two old network pieces as ordinary package classes:

    LegacyConv1dResNet   the old embedding (strain head, then PSD features)
    LegacyNSF            the old flow (64 coupling-spline + LU layers)

With them the paper model is a normal NPE(embedding, flow). Sampling,
log_prob, pin/unpin and all the reweighting scripts (should) work as they do for any
other newly constructed model.


=========================
Running the model:
==========================================

You need a converted model folder (the one published on Zenodo) and nflows:

    pip install "bilbyflow[legacy]"        # adds nflows==0.14

    python -m bilbyflow.scripts.reweight_real <model_dir> \
        --data-dir <event data> --noise-data-dir <noise data> \
        --prior-swap --do-single-stager

The folder's config.yaml contains the line
`model_format: legacy_v4`, and scripts.utils.build_npe uses (fingers crossed) the classes above
whenever it sees that line.





==============================
Converting a model (only if you trained one with the old scripts)
========================================================


A "v4 run directory" is the output folder of a training run made with the
pre-package scripts. It has to contain:

    config.yaml         the training configuration (layers, epochs, eras, etc)
    checkpoint.pt       the training checkpoint (the weights are read from
                        its `best_state` entry)
    standardiser.pkl    the input/parameter normalisation

Should only need to convert, with the following, once:

    python -m bilbyflow.legacy <v4_run_dir> <out_dir>

This then writes a folder the current package can load directly:

    <out_dir>/config.yaml        the same config plus `model_format: legacy_v4`
    <out_dir>/standardiser.pkl   the same standardiser, saved so it loads
                                 without the old scripts
    <out_dir>/npe.pt             the weights, renamed to the current package's layout

The original folder is not modified. The converted model gives the same
densities and samples as the original.






===============
Limits
================

Inference only. These classes primarily exist to reproduce the paper model; training
or fine-tuning with them is not supported. Only the paper configuration is
handled (conv1d_resnet embedding with PSD conditioning, no amplitude
context). Currently working on training a couple updated models with the same 
(and even possibly slightly _better_) performance.

"""

import argparse
import math
import os
import pickle
import re
from functools import partial

import torch
import torch.nn as nn
import yaml

from .data.standardiser import Standardiser
from .nn.embedding import StrainEmbedding, _Branch, psd_mlp
from .nn.flow import ConditionalFlow

__all__ = ["LegacyConv1dResNet", "LegacyNSF", "load_standardiser",
           "remap_state_dict", "convert", "MODEL_FORMAT"]

MODEL_FORMAT = "legacy_v4"



################
# embedding
####################################################################


class _V4Strain(nn.Module):
    """FD and TD branches -> MLP head. No PSD in the head (v4 layout)."""

    def __init__(self, cfg, n_masked, n_td, out):
        super().__init__()


        args = (list(cfg.get("conv1d_channels", [32, 64, 128, 128])),
                int(cfg.get("conv1d_kernel", 7)),
                int(cfg.get("conv1d_resnet_stem_out", 64)),
                cfg.get("conv1d_resnet_backbone", "resnet18"),
                out)

        
        self.fd_branch = _Branch(4, *args, n_masked)

        self.td_branch = _Branch(2, *args, n_td)
        
        self.head = nn.Sequential(
            nn.Linear(2 * out, 2 * out), nn.ELU(),
            nn.Dropout(float(cfg.get("conv1d_dropout", 0.1))),
            nn.Linear(2 * out, out))



    def forward(self, fd, td):

        return self.head(torch.cat([self.fd_branch(fd),
                                    self.td_branch(td)], dim=1))


class LegacyConv1dResNet(StrainEmbedding):
    """v4 context: [strain_embedding (embedding_output_dim) || psd_encoder
    (psd_encoder_out)] — 512 + 64 = 576 for the paper model."""

    blocks = ("fd", "td", "psd")

    def __init__(self, cfg, std=None, output_dim=None):

        if (cfg.get("embedding_type") != "conv1d_resnet"
                or not cfg.get("psd_conditioning", False)
                or cfg.get("amp_context", False)):
            raise ValueError(
                "LegacyConv1dResNet supports the paper configuration only: "
                "embedding_type=conv1d_resnet, psd_conditioning=true, "
                "amp_context=false")

        
        base = int(cfg.get("embedding_output_dim", 128))


        super().__init__(cfg, std,
                         base + int(cfg.get("psd_encoder_out", 64)))

        
        self.strain_embedding = _V4Strain(cfg, self.n_masked, self.n_td, base)


        self.psd_encoder = psd_mlp(2 * self.n_masked, cfg)



    def embed(self, fd, td, psd):

        return torch.cat([self.strain_embedding(fd, td),
                          self.psd_encoder(psd.flatten(1))], dim=1)



####################
#  flow 
####################################################################


class LegacyNSF(ConditionalFlow):
    """sbi 0.26 `build_nsf` with z-scoring off, rebuilt directly on nflows:

    num_transforms x [PiecewiseRationalQuadraticCouplingTransform (alternating
    mask, ResidualNet conditioner, linear tails), LULinear], standard-normal
    base. 
    
    Module names mirror the nflows' Flow so the old weights load by key.
    
    """

    def __init__(self, theta_dim, context_dim, num_transforms=64,
                 hidden_features=512, num_bins=24, dropout=0.0, bounds=None,
                 tail_bound=3.0, num_blocks=2, **_ignored):
        super().__init__(theta_dim, context_dim, bounds=bounds)


        # For most users, hopefully they won't be using the "legacy" model
            # so they shouldn't need to important a package that they won't
            # actually need (nflows). Sorry to those that like me probably won't 
            # look at the README for the old model properly
        try:
            from nflows import transforms as T
            from nflows.nn import nets
            from nflows.utils import torchutils


        except ImportError as e:
            raise ImportError(
                "the legacy (paper) model needs nflows: "
                "pip install 'nflows==0.14'") from e




        conditioner = partial(
            nets.ResidualNet,
            hidden_features=int(hidden_features),
            context_features=self.context_dim,
            num_blocks=int(num_blocks),
            activation=torch.relu,
            dropout_probability=float(dropout),
            use_batch_norm=False)



        layers = []
        for i in range(int(num_transforms)):

            layers.append(T.PiecewiseRationalQuadraticCouplingTransform(
                mask=torchutils.create_alternating_binary_mask(
                    self.theta_dim, even=(i % 2 == 0)),
                transform_net_create_fn=conditioner,
                num_bins=int(num_bins),
                tails="linear",
                tail_bound=float(tail_bound),
                apply_unconditional_transform=False))
            
            layers.append(T.LULinear(self.theta_dim, identity_init=True))

        self._transform = T.CompositeTransform(layers)
        self._log_z = 0.5 * self.theta_dim * math.log(2 * math.pi)




    def _base_log_prob(self, z):
        return -0.5 * (z ** 2).sum(-1) - self._log_z





    def log_prob(self, theta, context):
        z, logabsdet = self._transform(theta, context=context)
        return self._base_log_prob(z) + logabsdet

    def rsample_and_log_prob(self, n, context):
        """n draws and their densities in ONE pass. Returns (theta, log_q).
        No prior-box rejection — mask with in_bounds() yourself."""


        ctx = self._rows(int(n), context)

        z = torch.randn(ctx.shape[0], self.theta_dim,
                        device=ctx.device, dtype=ctx.dtype)
        
        theta, logabsdet = self._transform.inverse(z, context=ctx)

        return theta, self._base_log_prob(z) - logabsdet



    def _draw(self, n, context):
        return self.rsample_and_log_prob(n, context)[0]



    @staticmethod
    def _rows(n, context):

        if context.shape[0] == 1:                 # one event, n draws
            return context.expand(n, -1)
        
        if n == 1:                                # a batch, one draw each
            return context
        
        raise ValueError("LegacyNSF: n > 1 draws needs a single context row")




####################
# loading helpers
########################################################################
class _StdUnpickler(pickle.Unpickler):
    """v4 pickles record the class as __main__.Standardiser (or the training
    script's module). Same attributes — map it onto the package class."""

    def find_class(self, module, name):


        if name == "Standardiser":
            return Standardiser
        
        return super().find_class(module, name)


def load_standardiser(path):
    with open(path, "rb") as f:
        return _StdUnpickler(f).load()


# yes it's disgusting but it is what it is
_STEM = re.compile(r"\.stem\.net\.(\d+)\.(\d+)\.")


def remap_state_dict(v4_state):
    """v4 density-estimator keys -> NPE keys.

        net._transform.*           -> flow._transform.*
        net._embedding_net.net.*   -> embedding.*
        ...stem.net.<i>.<j>.*      -> ...stem.net.<3i+j>.*   (v4 nested each
                                      conv/BN/ELU block; v5 stems are flat)
    """


    out, unknown = {}, []
    for k, v in v4_state.items():

        if k.startswith("net._transform."):
            out["flow." + k[len("net."):]] = v

        elif k.startswith("net._embedding_net.net."):
            k2 = "embedding." + k[len("net._embedding_net.net."):]
            out[_STEM.sub(lambda m: ".stem.net.%d." %
                          (3 * int(m.group(1)) + int(m.group(2))), k2)] = v
        
        else:
            unknown.append(k)
    
    if unknown:
        raise RuntimeError(f"unrecognised v4 keys, e.g. {unknown[:5]} "
                           f"({len(unknown)} total)")
    return out


def convert(v4_dir, out_dir, checkpoint="checkpoint.pt"):
    """v4 run directory -> self-contained v5 model directory. Returns the NPE."""


    from .scripts.utils import build_npe

    with open(os.path.join(v4_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["model_format"] = MODEL_FORMAT



    std = load_standardiser(os.path.join(v4_dir, "standardiser.pkl"))

    ckpt_path = os.path.join(v4_dir, checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)



    if not (isinstance(ckpt, dict) and "best_state" in ckpt):
        raise RuntimeError(f"{ckpt_path}: expected a v4 training checkpoint "
                           f"with a 'best_state' entry")
    state = remap_state_dict(ckpt["best_state"])

    npe, _ = build_npe(cfg, std, embedding_cls=LegacyConv1dResNet,
                       flow_cls=LegacyNSF)
    missing, unexpected = npe.load_state_dict(state, strict=False)
    ok_missing = {"flow.prior_low", "flow.prior_high"}
    bad = [k for k in missing if k not in ok_missing
           and not k.endswith("num_batches_tracked")]
    if bad or unexpected:
        raise RuntimeError(
            "rebuilt model does not match the checkpoint\n"
            f"  missing ({len(bad)}): {bad[:6]}\n"
            f"  unexpected ({len(unexpected)}): {list(unexpected)[:6]}")
    npe.eval()




    cfg["legacy_source"] = dict(
        checkpoint=os.path.abspath(ckpt_path),
        epoch=int(ckpt.get("epoch", -1)),
        best_val_loss=float(ckpt.get("best_val_loss", float("nan"))))



    os.makedirs(out_dir, exist_ok=True)


    npe.save(os.path.join(out_dir, "npe.pt"))
    with open(os.path.join(out_dir, "standardiser.pkl"), "wb") as f:
        pickle.dump(std, f)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)



    n_par = sum(p.numel() for p in npe.parameters())
    print(f"converted {ckpt_path}\n"
          f"  best_state: epoch {cfg['legacy_source']['epoch']}, "
          f"val loss {cfg['legacy_source']['best_val_loss']:.4f}\n"
          f"  {len(state)} tensors, {n_par / 1e6:.1f}M parameters, "
          f"context {npe.embedding.context_dim}\n"
          f"  -> {out_dir}/ (config.yaml, standardiser.pkl, npe.pt)")

    
    return npe


def main():
    p = argparse.ArgumentParser(
        description="Convert a v4 (sbi/nflows) run directory into a v5 "
                    "model directory.")
    
    p.add_argument("v4_dir")

    p.add_argument("out_dir")

    p.add_argument("--checkpoint", default="checkpoint.pt")

    a = p.parse_args()
    convert(a.v4_dir, a.out_dir, a.checkpoint)


if __name__ == "__main__":
    main()
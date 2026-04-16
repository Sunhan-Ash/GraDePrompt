"""prompt_pool/taming-transformers/taming/models/instruct_vqgan.py

Lightweight module notes added for project readability.
"""

import torch
import torch.nn.functional as F
import pytorch_lightning as pl

from main import instantiate_from_config

from taming.modules.diffusionmodules.model import Encoder, Decoder
from taming.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer
from taming.modules.vqvae.quantize import GumbelQuantize
from taming.modules.vqvae.quantize import EMAVectorQuantizer

class VQModel(pl.LightningModule):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        n_embed,
        embed_dim,
        ckpt_path=None,
        ignore_keys=(),
        monitor=None,
        remap=None,
        sane_index_shape=False,  # tell vector quantizer to return indices as bhw
    ):
        super().__init__()
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        if monitor is not None:
            self.monitor = monitor
        # See <https://stackoverflow.com/questions/75907443/pytorch-lightning-works-on-cuda-but-throws-training-with-multiple-optimizers-is>
        # and <https://lightning.ai/docs/pytorch/stable/model/manual_optimization.html>.
        self.automatic_optimization = False

    @torch.no_grad()
    def init_from_ckpt(self, path, ignore_keys=()):
        sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        # Handle encoder input layer.
        if sd["encoder.conv_in.weight"].size(1) == 3:
            conv_in_weight: torch.Tensor = sd.pop("encoder.conv_in.weight")  # bias is okay
            torch.nn.init.xavier_normal_(self.encoder.conv_in.weight)
            self.encoder.conv_in.weight.data[:, :3, ...].copy_(conv_in_weight)
        msg = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}: {msg}")

    def encode(self, x, x_orig):
        inp = torch.cat((x - x_orig, x_orig), dim=1)
        h = self.encoder(inp)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant, x_orig):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        dec = dec + x_orig
        return dec

    def decode_code(self, code_b, x_orig):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b, x_orig)
        return dec

    def forward(self, x, x_orig):
        quant, diff, _ = self.encode(x, x_orig)
        dec = self.decode(quant, x_orig)
        return dec, diff

    def get_input(self, batch):
        x, x_orig = batch["image"], batch["orig_image"]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
        if len(x_orig.shape) == 3:
            x_orig = x_orig[..., None]
        x_orig = x_orig.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
        return x, x_orig

    def training_step(self, batch, batch_idx):
        x, x_orig = self.get_input(batch)

        opt_ae, opt_disc = self.optimizers()

        # autoencode
        xrec, qloss = self(x, x_orig)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                        last_layer=self.get_last_layer(), split="train")
        opt_ae.zero_grad()
        self.manual_backward(aeloss)
        opt_ae.step()

        self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)

        # discriminator
        xrec, qloss = self(x, x_orig)  # xrec may change after AE is updated
        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
        opt_disc.zero_grad()
        self.manual_backward(discloss)
        opt_disc.step()

        self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)

    def validation_step(self, batch, batch_idx):
        x, x_orig = self.get_input(batch)
        xrec, qloss = self(x, x_orig)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                        last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        rec_loss = log_dict_ae["val/rec_loss"]
        # self.log("val/rec_loss", rec_loss,
        #            prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # self.log("val/aeloss", aeloss,
        #            prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(list(self.encoder.parameters()) +
                                  list(self.decoder.parameters()) +
                                  list(self.quantize.parameters()) +
                                  list(self.quant_conv.parameters()) +
                                  list(self.post_quant_conv.parameters()),
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        x, x_orig = self.get_input(batch)
        x = x.to(self.device)
        x_orig = x_orig.to(self.device)
        xrec, _ = self(x, x_orig)
        log["inputs"] = x
        log["origs"] = x_orig
        log["reconstructions"] = xrec
        return log

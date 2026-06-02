"""Training entry for GroDePrompt.

This script wires together:
- model (`GroDePrompt_model`)
- prompt supervision loss (`DegradationPromptLoss`)
- datasets/dataloaders
- Lightning trainer/checkpoint logic
"""

import torch
import torch.nn as nn
from lightning.pytorch.strategies import DDPStrategy
import torch.optim as optim
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric, MaxMetric, StructuralSimilarityIndexMeasure
from net.model import GroDePrompt_model
from net.loss import DegradationPromptLoss
from utils.schedulers import LinearWarmupCosineAnnealingLR
import torchvision
import os
from options import options as opt
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger,TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from utils.fundus_dataset import FundusTestDataset,TrainDataset

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VQGAN_CKPT_PATH = os.path.join(
    PROJECT_ROOT,
    "prompt_pool",
    "taming-transformers",
    "logs",
    "2025-12-17T20-27-41_prompt_vqgan",
    "checkpoints",
    "epoch=000034.ckpt",
)
VQGAN_CONFIG_PATH = os.path.join(
    PROJECT_ROOT, "prompt_pool", "taming-transformers", "configs", "prompt_vqgan.yaml"
)


class PromptIRModel(pl.LightningModule):
    """Lightning wrapper around GroDePrompt model and losses."""

    def __init__(self):
        super().__init__()
        self.loss_fn_L1  = nn.L1Loss()
        self.prompt_loss = DegradationPromptLoss(
            vqgan_ckpt_path=VQGAN_CKPT_PATH,
            vqgan_config_path=VQGAN_CONFIG_PATH,
        )
        self.net = GroDePrompt_model()

        self.val_ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)
        self.save_dir = opt.output_path # 定义一个保存图像的目录
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.best_val_ssim = 0.0 
        # 2. Loss 平均值计算器 (MeanMetric 会自动处理累加和平均)
        self.val_loss_l1_metric = MeanMetric()
        self.val_loss_prompt_metric = MeanMetric()
        self.val_loss_metric = MeanMetric()
        # 2. Test Metrics (新增：防止 test_step 报错)
        self.test_ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)
        self.test_loss_metric = MeanMetric()
        # 3. 专门用来记录历史最佳 SSIM 的指标
        self.val_best_ssim_metric = MaxMetric()
        # 这个变量用于 checkpoint 保存/加载时的兼容
        self.best_val_ssim = 0.0 

    def forward(self,x):
        # x: [B, 3, H, W]
        return self.net(x)
    
    def training_step(self, batch, batch_idx):
        # batch format from TrainDataset:
        # ([clean_name, de_id], degrad_patch, clean_patch)
        # degrad_patch/clean_patch: [B, 3, patch, patch]
        ([clean_name, de_id], degrad_patch, clean_patch) = batch
        # restored: [B, 3, patch, patch], prompt: [B, 256, patch/16, patch/16]
        restored, prompt = self.net(degrad_patch)

        lossL1 = self.loss_fn_L1(restored,clean_patch)
        loss_prompt = self.prompt_loss(clean_img = clean_patch, degraded_img = degrad_patch, predicted_prompt = prompt)
        loss = lossL1 + loss_prompt
        # Logging to TensorBoard (if installed) by default
        self.log("train_loss_L1", lossL1, prog_bar=True)
        self.log("train_loss_prompt", loss_prompt, prog_bar=True)
        self.log("train_loss", loss, prog_bar=True)
        return loss
    def validation_step(self,batch,batch_idx):
        # Validation batch format:
        # ([clean_name], degrad_patch, clean_patch)
        ([clean_name], degrad_patch, clean_patch) = batch
        restored, prompt = self.net(degrad_patch)
        loss_L1 = self.loss_fn_L1(restored, clean_patch)
        loss_prompt = self.prompt_loss(clean_img=clean_patch, degraded_img=degrad_patch, predicted_prompt=prompt)
        loss = loss_L1 + loss_prompt
        # 3. 更新指标 (Update Metrics)
        # 注意：这里只是把数据塞进去，它内部会自动处理，不会触发通信，所以很快
        self.val_ssim_metric.update(restored, clean_patch)
        self.val_loss_l1_metric.update(loss_L1)
        self.val_loss_prompt_metric.update(loss_prompt)
        self.val_loss_metric.update(loss)
    
    
    def on_validation_epoch_end(self):
        # 1. 计算本 Epoch 的平均值 (Compute)
        # compute() 会自动处理 DDP 同步 (AllGather/Reduce)，算出全局准确的平均值
        # 这一步是安全的，TorchMetrics 内部处理了死锁风险
        current_ssim = self.val_ssim_metric.compute()
        current_loss_l1 = self.val_loss_l1_metric.compute()
        current_loss_prompt = self.val_loss_prompt_metric.compute()
        current_loss = self.val_loss_metric.compute()
        
        # 2. 更新历史最佳 SSIM
        self.val_best_ssim_metric.update(current_ssim)
        best_ssim = self.val_best_ssim_metric.compute()

        # 3. 统一 Log (Log everything)
        # 因为上面 compute() 已经同步过了，这里 log 只是为了显示和记录
        # sync_dist=False (默认) 即可，因为数据已经是全局平均值了
        self.log_dict({
            "val_ssim": current_ssim,
            "val_loss_l1": current_loss_l1,
            "val_loss_prompt": current_loss_prompt,
            "val_loss": current_loss,
            "best_val_ssim": best_ssim
        }, prog_bar=True, logger=True)
        
        # 4. 重置指标 (Reset)
        # 必须重置，否则下个 Epoch 会把这个 Epoch 的数据也算进去
        self.val_ssim_metric.reset()
        self.val_loss_l1_metric.reset()
        self.val_loss_prompt_metric.reset()
        self.val_loss_metric.reset()
        # 注意：best_ssim 不需要 reset，因为它要记录历史最佳

    def test_step(self, batch, batch_idx):
        ([clean_name], degrad_patch, clean_patch) = batch
        # test forward returns (restored, prompt_feature), prompt is unused for metrics.
        restored, _ = self.net(degrad_patch)

        loss = self.loss_fn_L1(restored, clean_patch)
        
        # [修复] 使用专门定义的 test metric
        self.test_ssim_metric.update(restored, clean_patch)
        self.test_loss_metric.update(loss)

        # 保存图像逻辑 (保持不变)
        for i in range(restored.size(0)):
            img_name = clean_name[i]
            save_path = os.path.join(self.save_dir, img_name)
            torchvision.utils.save_image(restored[i], save_path)

    def on_test_epoch_end(self):
        # [新增] Test 结束时的 Log
        avg_ssim = self.test_ssim_metric.compute()
        avg_loss = self.test_loss_metric.compute()
        
        self.log("test_ssim", avg_ssim)
        self.log("test_loss", avg_loss)
        
        self.test_ssim_metric.reset()
        self.test_loss_metric.reset()

    def lr_scheduler_step(self,scheduler,metric):
        scheduler.step(self.current_epoch)
        lr = scheduler.get_lr()
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=2e-4)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=15,max_epochs=150)

        return [optimizer],[scheduler]

    def on_save_checkpoint(self, checkpoint):
        checkpoint['current_val_ssim'] = self.best_val_ssim
    
    def on_load_checkpoint(self, checkpoint):
        # get方法的第二个参数是默认值，防止加载旧模型时报错
        self.best_val_ssim = checkpoint.get('best_val_ssim', 0.0)






def main():
    # Print parsed runtime options for reproducibility/debug.
    print("Options")
    print(opt)
    if opt.wblogger is not None:
        logger  = WandbLogger(project=opt.wblogger,name="PromptIR-Fundus-Train")
    else:
        logger = TensorBoardLogger(save_dir = "logs/")

    # Train on mixed degradation categories; validate/test on fundus test split.
    trainset = TrainDataset(opt)
    checkpoint_callback_best = ModelCheckpoint(
        dirpath=opt.ckpt_dir,
        filename='best-{epoch:03d}-{val_ssim:.4f}', # 文件名带上分数
        monitor="val_ssim",  # 用ssim来判断最优模型
        mode="max",  # ssim越高越好
        save_top_k=2
    )

    # 2. 总是保存最新的模型 (用于断点续训/崩溃恢复)
    # 这会在 ckpt_dir 下生成一个 'last.ckpt'
    checkpoint_callback_last = ModelCheckpoint(
        dirpath=opt.ckpt_dir,
        filename='last', 
        save_last=True # 重点是这个参数
    )
    trainloader = DataLoader(trainset, batch_size=opt.batch_size, pin_memory=True, shuffle=True,
                             drop_last=True, num_workers=opt.num_workers)
    testset = FundusTestDataset(opt)
    testloader = DataLoader(testset, batch_size=opt.batch_size, pin_memory=True, shuffle=False,
                             num_workers=opt.num_workers, drop_last=True)
    model = PromptIRModel()
    # 把两个回调都加进去
    callbacks_list = [checkpoint_callback_best, checkpoint_callback_last]
    trainer = pl.Trainer(  max_epochs=opt.epochs,accelerator="gpu",devices=opt.num_gpus,strategy=DDPStrategy(find_unused_parameters=True),logger=logger,callbacks=callbacks_list,limit_val_batches=1.0)
    # Resume behavior:
    # 1) use opt.resume_path by default
    # 2) if opt.resume=True and last.ckpt exists in ckpt_dir, prefer last.ckpt
    resume_path = opt.resume_path
    last_ckpt_path = os.path.join(opt.ckpt_dir, "last.ckpt")
    if opt.resume and os.path.exists(last_ckpt_path):
        resume_path = last_ckpt_path
        print(f"Found last.ckpt, resuming training from: {resume_path}")

    trainer.fit(model=model,  train_dataloaders=trainloader,val_dataloaders=testloader, ckpt_path=resume_path)
    trainer.test(model=model,dataloaders=testloader,ckpt_path="best")


if __name__ == '__main__': 
    main()




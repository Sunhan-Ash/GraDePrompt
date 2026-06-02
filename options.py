"""options.py

Lightweight module notes added for project readability.
"""

import argparse
import os

parser = argparse.ArgumentParser()
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Input Parameters
parser.add_argument('--cuda', type=int, default=0)

parser.add_argument('--epochs', type=int, default=300, help='maximum number of epochs to train the total model.')
parser.add_argument('--batch_size', type=int,default=8,help="Batch size to use per GPU")
parser.add_argument('--lr', type=float, default=2e-4, help='learning rate of encoder.')

parser.add_argument('--de_type', nargs='+', default=['type_1','type_2','type_3','type_4','type_5','type_6','type_7'],
                    help='which type of degradations is training and testing for.')

parser.add_argument('--patch_size', type=int, default=128, help='patchsize of input.')
parser.add_argument('--num_workers', type=int, default=8, help='number of workers.')
parser.add_argument('--prompt_path',type=str,default=os.path.join(PROJECT_ROOT, 'prompt_pool', 'prompt.pt'), help='Prompt_pool的路径')
parser.add_argument('--clip_model_name',type=str,default='ViT-B-16',help="clip模型的名字")

# data path
parser.add_argument('--data_file_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data_dir_small/', help='where clean images of denoising saves.')
parser.add_argument('--type_1_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/001/',
                    help='where clean images of type_1 saves.')
parser.add_argument('--type_2_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/010/',
                    help='where clean images of type_2 saves.')
parser.add_argument('--type_3_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/011/',
                    help='where clean images of type_3 saves.')
parser.add_argument('--type_4_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/100/',
                    help='where clean images of type_4 saves.')
parser.add_argument('--type_5_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/101/',
                    help='where clean images of type_5 saves.')
parser.add_argument('--type_6_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/110/',
                    help='where clean images of type_6 saves.')
parser.add_argument('--type_7_dir', type=str, default='/data/xusunhan/AIR/DA-RCOT-main/data/Train_fundus_small/111/',
                    help='where clean images of type_7 saves.')
parser.add_argument("--test_dir",type=str,default="/data/xusunhan/AIR/fundus_seg/Retinal-vessel-segmentation/DRIVE/test_data/")
parser.add_argument('--output_path', type=str, default="output/test_AirNet_DRIVE", help='output save path')
parser.add_argument('--ckpt_path', type=str, default="test_AirNet_DRIVE", help='checkpoint save path')
parser.add_argument("--wblogger",type=str,default="",help = "Determine to log to wandb or not and the project name")
parser.add_argument("--ckpt_dir",type=str,default="test_AirNet_DRIVE",help = "Name of the Directory where the checkpoint is to be saved")
parser.add_argument("--num_gpus",type=int,default= 2,help = "Number of GPUs to use for training")
parser.add_argument("--resume",type=bool,default= False ,help = "resume or not")
parser.add_argument(
    "--resume_path",
    type=str,
    default=os.path.join(PROJECT_ROOT, "train_ckpt_our_model11", "best-epoch=190-val_ssim=0.9457.ckpt"),
    help="checkpoint path for trainer.fit(..., ckpt_path=...)",
)
options = parser.parse_args()


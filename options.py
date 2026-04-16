"""options.py

Lightweight module notes added for project readability.
"""

import argparse
import os

parser = argparse.ArgumentParser()
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
TRAIN_ROOT = os.path.join(DATA_ROOT, "train")
WEIGHTS_ROOT = os.path.join(PROJECT_ROOT, "weights")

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
parser.add_argument('--data_file_dir', type=str, default=os.path.join(DATA_ROOT, 'data_dir'), help='directory containing type_X image path files.')
parser.add_argument('--type_1_dir', type=str, default=os.path.join(TRAIN_ROOT, '001'),
                    help='where clean images of type_1 saves.')
parser.add_argument('--type_2_dir', type=str, default=os.path.join(TRAIN_ROOT, '010'),
                    help='where clean images of type_2 saves.')
parser.add_argument('--type_3_dir', type=str, default=os.path.join(TRAIN_ROOT, '011'),
                    help='where clean images of type_3 saves.')
parser.add_argument('--type_4_dir', type=str, default=os.path.join(TRAIN_ROOT, '100'),
                    help='where clean images of type_4 saves.')
parser.add_argument('--type_5_dir', type=str, default=os.path.join(TRAIN_ROOT, '101'),
                    help='where clean images of type_5 saves.')
parser.add_argument('--type_6_dir', type=str, default=os.path.join(TRAIN_ROOT, '110'),
                    help='where clean images of type_6 saves.')
parser.add_argument('--type_7_dir', type=str, default=os.path.join(TRAIN_ROOT, '111'),
                    help='where clean images of type_7 saves.')
parser.add_argument("--test_dir", type=str, default=os.path.join(DATA_ROOT, "test"))
parser.add_argument('--output_path', type=str, default=os.path.join(PROJECT_ROOT, "output", "test_GroDePrompt"), help='output save path')
parser.add_argument('--ckpt_path', type=str, default=os.path.join(PROJECT_ROOT, "checkpoints"), help='checkpoint save path')
parser.add_argument("--wblogger", type=str, default="", help="WandB project name; leave empty to use local TensorBoard logs")
parser.add_argument("--ckpt_dir", type=str, default=os.path.join(PROJECT_ROOT, "checkpoints"), help="Name of the directory where checkpoints are saved")
parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for training")
parser.add_argument("--resume", action="store_true", help="resume from ckpt_dir/last.ckpt when available")
parser.add_argument(
    "--resume_path",
    type=str,
    default="",
    help="checkpoint path for trainer.fit(..., ckpt_path=...)",
)
parser.add_argument(
    "--retfound_path",
    type=str,
    default=os.path.join(WEIGHTS_ROOT, "RETFound_mae_natureCFP.pth"),
    help="path to RETFound pretrained weights",
)
parser.add_argument(
    "--vqgan_ckpt_path",
    type=str,
    default=os.path.join(WEIGHTS_ROOT, "vqgan", "epoch=000034.ckpt"),
    help="path to VQGAN checkpoint used for prompt supervision",
)
parser.add_argument(
    "--vqgan_config_path",
    type=str,
    default=os.path.join(PROJECT_ROOT, "prompt_pool", "taming-transformers", "configs", "prompt_vqgan.yaml"),
    help="path to VQGAN config file",
)
options = parser.parse_args()

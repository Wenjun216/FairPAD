import sys
sys.path.append('..')

import os
import argparse
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from dataset import TrainDataset, ValDataset, TestDataset, ApplyWeightedRandomSampler
from fairmodel import FairViT
from utils import AvgrageMeter, performances_cross_db, compute_video_score

from sklearn.metrics import roc_auc_score
import random
import warnings
warnings.filterwarnings("ignore")

torch.autograd.set_detect_anomaly(True)

# ------------------- 配置参数 ------------------- #
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default='Gender_FairVit_MMD_test', type=str)
    parser.add_argument("--model_name", default='vit_base_patch16_224', type=str)
    parser.add_argument("--training_csv", type=str, default='/media/meiling/Data/code/multisource_wwj/experiment-csv/protocol_1/train_fuse.csv', required=False)
    parser.add_argument("--val_csv", type=str, default='/media/meiling/Data/code/multisource_wwj/experiment-csv/protocol_1/dev_fuse.csv', required=False)
    parser.add_argument(
                            "--test_csvs",
                            type=str,
                            nargs='+',
                            required=False,
                            default=[
                                "/media/meiling/Data/code/multisource_wwj/experiment-csv/protocol_1/test_all.csv",
                                "/media/meiling/Data/code/multisource_wwj/experiment-csv/protocol_1/genderbias_test_man.csv",
                                "/media/meiling/Data/code/multisource_wwj/experiment-csv/protocol_1/genderbias_test_woman.csv"
                            ]
                        )
    parser.add_argument(
                            "--attributes",
                            type=str,
                            nargs='+',
                            default=['all', 'man', 'woman']
                        )
    parser.add_argument("--input_shape", default=(224, 224), type=lambda x: tuple(map(int, x.split(','))))
    parser.add_argument("--max_epoch", default=20, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--pretrain", action='store_true')
    parser.add_argument("--num_classes", default=2, type=int)
    parser.add_argument("--backbone_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--lambda_adv", type=float, default=1.0)
    parser.add_argument("--lambda_mmd", type=float, default=0.5)
    parser.add_argument("--enable_fairness_head", action='store_true')
    parser.add_argument("--enable_grl", action='store_true')
    parser.add_argument("--enable_mmd", action='store_true')
    parser.add_argument("--output_dir", default='outputs/', type=str)
    parser.add_argument("--log_dir", default='logs/', type=str)
    args = parser.parse_args()
    return args

def save_checkpoint(save_path, epoch, model, loss, lr_scheduler, optimizer):
    save_state = {'model': model.state_dict(),
              'optimizer': optimizer.state_dict(),
              'lr_scheduler': lr_scheduler.state_dict(),
              'loss': loss,
              'epoch': epoch}
    torch.save(save_state, save_path)

# ---------- warmup 调度器 ---------- #
def warmup_lambda(epoch_ratio):
    return 2 / (1 + np.exp(-10 * epoch_ratio)) - 1


def run_training(args):
    print('enable_pretrain', args.pretrain)
    print('enable_grl', args.enable_grl)
    print('enable_fairness_head', args.enable_fairness_head)
    print('enable_mmd', args.enable_mmd)
    
    # --- dataset & dataloader --- #
    train_dataset = TrainDataset(args.training_csv, args.input_shape, attr_idx=len(args.attributes)-1)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=ApplyWeightedRandomSampler(args.training_csv), num_workers=16, pin_memory=True, drop_last=True)
    val_dataset = ValDataset(args.val_csv, args.input_shape, attr_idx=len(args.attributes)-1)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=16, pin_memory=True)
    test_loaders = [DataLoader(TestDataset(csv, args.input_shape, attr_idx=len(args.attributes)-1), batch_size=args.batch_size, shuffle=False, num_workers=16, pin_memory=True) for csv in args.test_csvs]

    # --- output dirs --- #
    checkpoint_save_dir = os.path.join(args.output_dir, args.prefix)
    os.makedirs(checkpoint_save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # --- model --- #
    model = FairViT(
        model_name=args.model_name,
        num_classes=args.num_classes,
        num_sensitive=len(args.attributes)-1,
        lambda_adv=0.0,
        lambda_mmd=0.0,
        pretrained=args.pretrain,
        enable_fairness_head=args.enable_fairness_head,
        enable_grl=args.enable_grl,
        enable_mmd=args.enable_mmd,
    )
    model = torch.nn.DataParallel(model).cuda()

    # --- optimizer & scheduler --- #
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "vit" in n and p.requires_grad], "lr": args.backbone_lr},
        {"params": [p for n, p in model.named_parameters() if ("classifier" in n or "fairness_head" in n) and p.requires_grad], "lr": args.head_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30,45], gamma=0.5)
    criterion_task = torch.nn.CrossEntropyLoss().cuda()
    criterion_fairness = torch.nn.CrossEntropyLoss().cuda()
    scaler = torch.cuda.amp.GradScaler()

    # --- logging --- #
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.log_dir, f'{args.prefix}.log')),
            logging.StreamHandler()
        ]
    )
    logging.info(str(args))

    for epoch in range(1, args.max_epoch + 1):
        model.train()
        loss_total, task_loss_total, fairness_loss_total, mmd_loss_total = AvgrageMeter(), AvgrageMeter(), AvgrageMeter(), AvgrageMeter()
        p = epoch / args.max_epoch
        model.module.lambda_adv = args.lambda_adv * warmup_lambda(p)
        model.module.lambda_mmd = args.lambda_mmd * warmup_lambda(p)

        for data in tqdm(train_loader, desc=f"Epoch {epoch}"):
            raw = data["images"].cuda()
            live_labels = data["live_labels"].long().cuda()
            demographic_labels = data["demo_labels"].long().cuda()
            with torch.cuda.amp.autocast():
                live_pred, fairness_pred, mmd_loss = model(raw, demographic_labels, compute_mmd_loss=args.enable_mmd)
                task_loss = criterion_task(live_pred, live_labels)
                loss = task_loss
                fairness_loss = torch.tensor(0.0, device=raw.device)
                if args.enable_fairness_head and fairness_pred is not None:
                    fairness_loss = criterion_fairness(fairness_pred, demographic_labels)
                    loss += fairness_loss  # 只要 fairness_head 开了就加
                if args.enable_mmd:
                    loss += mmd_loss

            loss_total.update(loss.item(), raw.size(0))
            task_loss_total.update(task_loss.item(), raw.size(0))
            fairness_loss_total.update(fairness_loss.item(), raw.size(0))
            mmd_loss_total.update(mmd_loss.item(), raw.size(0))


            optimizer.zero_grad()
            scaler.scale(loss).backward()
            clip_grad_norm_(model.parameters(), max_norm=5, norm_type=2)
            scaler.step(optimizer)
            scaler.update()

        lr_scheduler.step()
        logging.info(f'Epoch: {epoch}, loss={loss_total.avg:.4f}, task={task_loss_total.avg:.4f}, fairness={fairness_loss_total.avg:.4f}, mmd={mmd_loss_total.avg:.4f}')
        torch.save( model.state_dict(), os.path.join(checkpoint_save_dir, '{}.pth'.format(epoch)))

        print ('------------ val  and test -------------------')
        AUC_value, apcer, bpcer, HTER_value, best_threshold = test_model(model, val_loader)
        logging.info(f"Val: AUC={AUC_value:.4f}, APCER={apcer:.4f}, BPCER={bpcer:.4f}, HTER={HTER_value:.4f}, Threshold={best_threshold:.4f}")
        
        for test_loader, attr in zip(test_loaders, args.attributes):
            test_apcer, test_bpcer, test_HTER_value, test_AUC = fixedthreshold_test_model(model, test_loader, best_threshold, video_format=True, save_scores=False)
            logging.info(f"Test {attr}: APCER={test_apcer:.4f}, BPCER={test_bpcer:.4f}, HTER={test_HTER_value:.4f}, AUC={test_AUC:.4f}")

        lr_scheduler.step()


def test_model(model, data_loader, video_format=True):
    model.eval()

    raw_test_scores, gt_labels = [], []
    raw_scores_dict = []
    raw_test_video_ids = []
    with torch.no_grad():
        # for train
        for i, data in enumerate(tqdm(data_loader)):
            raw, labels, img_pathes = data["images"].cuda(), data["live_labels"], data["img_path"]

            output, _, _ = model(raw)
            raw_scores = output.softmax(dim=1)[:, 1].cpu().data.numpy()
            #raw_scores = 1 - raw_scores
            raw_test_scores.extend(raw_scores)
            gt_labels.extend(labels.data.numpy())

            for j in range(raw.shape[0]):
                image_name = os.path.splitext(os.path.basename(img_pathes[j]))[0]
                video_id = os.path.join(os.path.dirname(img_pathes[j]), image_name.rsplit('_', 1)[0])
                raw_test_video_ids.append(video_id)

        if video_format:
            raw_test_scores, gt_labels, _ = compute_video_score(raw_test_video_ids, raw_test_scores, gt_labels)
        raw_test_stats = [np.mean(raw_test_scores), np.std(raw_test_scores)]
        raw_test_scores = (raw_test_scores - raw_test_stats[0]) / raw_test_stats[1]

        AUC_values, apcer, bpcer, HTER_values, best_threshold = performances_cross_db(raw_test_scores, gt_labels)

    return AUC_values, apcer, bpcer, HTER_values, best_threshold


def save_scores_to_csv(raw_test_scores, pred_labels, new_video_ids, file_path):
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    # 打开文件并写入数据
    with open(file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Video_ID', 'Predicted_Score', 'Predicted_Label'])

        # 写入每一行的数据
        for video_id, score, label in zip(new_video_ids, raw_test_scores, pred_labels):
            writer.writerow([video_id, score, label])


def fixedthreshold_test_model(model, data_loader, best_threshold, video_format=True, save_scores=True):

    raw_test_scores, gt_labels = [], []
    raw_scores_dict = []
    raw_test_video_ids = []

    model.eval()
    with torch.no_grad():
        for i, data in enumerate(tqdm(data_loader)):
            raw, labels, img_pathes = data["images"].cuda(), data["live_labels"], data["img_path"]
            output, _, _= model(raw)

            raw_scores = output.softmax(dim=1)[:, 1].cpu().data.numpy()
            raw_test_scores.extend(raw_scores)
            gt_labels.extend(labels.data.numpy())

            for j in range(raw.shape[0]):
                image_name = os.path.splitext(os.path.basename(img_pathes[j]))[0]
                video_id = os.path.join(os.path.dirname(img_pathes[j]), image_name.rsplit('_', 1)[0])
                raw_test_video_ids.append(video_id)

        if video_format:
            raw_test_scores, gt_labels, new_video_ids = compute_video_score(raw_test_video_ids, raw_test_scores, gt_labels)

        raw_test_stats = [np.mean(raw_test_scores), np.std(raw_test_scores)]
        raw_test_scores = (raw_test_scores - raw_test_stats[0]) / raw_test_stats[1]

        # 根据固定阈值进行分类
        pred_labels = (np.round(np.array(raw_test_scores), 4) >= best_threshold).astype(int)
        AUC_value = roc_auc_score(gt_labels,raw_test_scores)

        # 计算 APCER 和 BPCER
        n_negative = np.sum(np.array(gt_labels) == 0.0)
        n_positive = np.sum(np.array(gt_labels) == 1.0)

        apcer = np.sum((pred_labels == 1) & (np.array(gt_labels) == 0.0)) / n_negative
        bpcer = np.sum((pred_labels == 0) & (np.array(gt_labels) == 1.0)) / n_positive
        HTER_value = (apcer + bpcer) / 2.0

        if save_scores:
            file_path = args.testscore_save_path
            save_scores_to_csv(raw_test_scores, pred_labels, new_video_ids, file_path)

    return apcer, bpcer, HTER_value, AUC_value


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.

    #torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)

if __name__ == "__main__":

    torch.cuda.empty_cache()
    #cudnn.benchmark = True
    set_seed(seed=777)
    args = parse_args()
    run_training(args)

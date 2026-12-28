"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import time
import json
import datetime
from pathlib import Path

import torch

from ..misc import dist_utils, stats

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate
from ..optim.lr_scheduler import FlatCosineLRScheduler


class DetSolver(BaseSolver):

    def fit(self, ):
        self.train()
        args = self.cfg

        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-"*42 + "Start training" + "-"*43)

        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            print("     ## Using Self-defined Scheduler-{} ## ".format(args.lrsheduler))
            self.lr_scheduler = FlatCosineLRScheduler(self.optimizer, args.lr_gamma, iter_per_epoch, total_epochs=args.epoches, 
                                                warmup_iter=args.warmup_iter, flat_epochs=args.flat_epoch, no_aug_epochs=args.no_aug_epoch)
            self.self_lr_scheduler = True
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        top1 = 0
        best_stat = {'epoch': -1, }
        best_test_stats = None
        resume_meta = self._load_resume_meta()
        if resume_meta is not None:
            # Resume: restore the real best so far instead of re-evaluating last.pth
            best_stat = resume_meta['best_stat']
            top1 = resume_meta['top1']
            best_test_stats = resume_meta['best_test_stats']
            print(f'Restored best_stat from checkpoint: {best_stat}, top1: {top1}')
            self._cleanup_after_crash(best_test_stats)
        # evaluate again before resume training (old checkpoints without best_stat)
        elif self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            for k in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]

        best_stat_print = best_stat.copy()
        if resume_meta is not None:
            best_stat_print = resume_meta['best_stat_print']
        start_time = time.time()
        start_epoch = self.last_epoch + 1

        # Get GPU transforms pipeline if enabled
        gpu_transforms = None
        if hasattr(self.train_dataloader.dataset, '_transforms') and self.train_dataloader.dataset._transforms is not None:
            gpu_transforms = self.train_dataloader.dataset._transforms.get_gpu_pipeline()
            if gpu_transforms is not None:
                gpu_transforms = gpu_transforms.to(self.device)
                gpu_transforms.train()
                print(f"     ### GPU Transforms pipeline loaded and moved to {self.device} ###")

        # Get GPU interpolate config if enabled
        multiscale_cfg = None
        collate_fn = self.train_dataloader.collate_fn
        if hasattr(collate_fn, 'gpu_interpolate') and collate_fn.gpu_interpolate:
            multiscale_cfg = {
                'scales': collate_fn.scales,
                'stop_epoch': collate_fn.stop_epoch,
            }
            print(f"     ### GPU Interpolate enabled - scales: {collate_fn.scales} ###")

        # Pass resolved configs from dataset to criterion (names → IDs)
        dataset = self.train_dataloader.dataset
        if hasattr(dataset, 'ignore_tags_resolved'):
            self.criterion.ignore_tags_resolved = dataset.ignore_tags_resolved
            print(f"     ### Ignore tags resolved: {self.criterion.ignore_tags_resolved} ###")
        if hasattr(dataset, 'suppress_classes_resolved'):
            resolved = dataset.suppress_classes_resolved
            suppress_source_ids = set(resolved.keys())
            # Criterion: full mapping {source_id: [suppress_ids]}
            self.criterion.suppress_classes = resolved
            # Decoder: set of source IDs for denoising filter
            model = self.model.module if hasattr(self.model, 'module') else self.model
            model.decoder.suppress_source_ids = suppress_source_ids
            print(f"     ### Suppress classes resolved: {resolved} ###")

        for epoch in range(start_epoch, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')

            train_stats = train_one_epoch(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                profile_sync=args.profile_sync,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                gpu_transforms=gpu_transforms,
                multiscale_cfg=multiscale_cfg,  # NEW: GPU multi-scale interpolate
            )

            if not self.self_lr_scheduler:  # update by epoch 
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1

            module = self.ema.module if self.ema else self.model
            # Validate every val_freq-th epoch, but always the last stage-1 epoch (stage 2 starts from
            # the best stage-1 model) and every stage-2 epoch (they decide the final model)
            stop_epoch = self.train_dataloader.collate_fn.stop_epoch
            if epoch % args.val_freq == 0 or epoch + 1 >= min(stop_epoch, args.epoches):
                test_stats, coco_evaluator = evaluate(
                    module,
                    self.criterion,
                    self.postprocessor,
                    self.val_dataloader,
                    self.evaluator,
                    self.device
                )
            else:
                test_stats, coco_evaluator = {}, None

            # TODO
            metrics_correct_name = ["mAP", "mAP@0.5", "mAP@0.75", "mAP_s", "mAP_m", "mAP_l",
                                    "AR@[IoU=0.50:0.95_area=all_maxDets=1]",
                                    "AR@[IoU=0.50:0.95_area=all_maxDets=10]",
                                    "AR@[IoU=0.50:0.95_area=all_maxDets=100]"
                                    "AR@[IoU=0.50:0.95_area=small]",
                                    "AR@[IoU=0.50:0.95_area=medium]",
                                    "AR@[IoU=0.50:0.95_area=large]",
                                    "AR@[IoU=0.50]",
                                    "AR@[IoU=0.75]"
            ]
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}'.format(k), v, epoch)
                        self.writer.add_scalar(f'Test/{k}_{metrics_correct_name[i]}'.format(k), v, epoch)

                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print['epoch'] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        # Save metrics for ls
                        with open(self.output_dir / 'metrics.json', 'w') as f:
                            json.dump(test_stats, f)
                        best_test_stats = test_stats
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                        else:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                best_stat_print[k] = max(best_stat[k], top1)

                if best_stat['epoch'] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[k][0] > top1:
                            top1 = test_stats[k][0]
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                    else:
                        top1 = max(test_stats[k][0], top1)
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    best_stat = {'epoch': -1, }
                    self.ema.decay -= 0.0001
                    self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                    print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')


            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if dist_utils.is_main_process():
                with Path("/result/log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    Path("/result/eval").mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval, Path("/result/eval") / name)

            # Stage 1 only: stage 2 reloads best_stg1.pth (overwrites last_epoch),
            # so a stage-2 crash resumes from the end of stage 1 and replays stage 2
            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                state = self.state_dict()
                state['best_stat'] = best_stat
                state['top1'] = top1
                state['best_stat_print'] = best_stat_print
                state['best_test_stats'] = best_test_stats
                checkpoint_paths = [self.output_dir / 'last.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(state, checkpoint_path)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def _load_resume_meta(self):
        """best_stat/top1 saved in the resume checkpoint, None for old checkpoints."""
        if not self.cfg.resume:
            return None
        state = torch.load(self.cfg.resume, map_location='cpu')
        if 'best_stat' not in state:
            return None
        return {k: state[k] for k in ('best_stat', 'top1', 'best_stat_print', 'best_test_stats')}

    def _cleanup_after_crash(self, best_test_stats):
        """last.pth is always from stage 1, so stage 2 is replayed from scratch:
        drop best_stg2.pth of the crashed run, restore metrics.json of the best stage-1 epoch
        and drop log.txt lines of epochs that will be trained again."""
        if not self.output_dir or not dist_utils.is_main_process():
            return
        stale = self.output_dir / 'best_stg2.pth'
        if stale.exists():
            print(f'Remove {stale} from the crashed run, stage 2 will be replayed')
            stale.unlink()
        if best_test_stats is not None:
            with open(self.output_dir / 'metrics.json', 'w') as f:
                json.dump(best_test_stats, f)
        log_file = Path("/result/log.txt")
        if log_file.exists():
            kept = []
            for line in log_file.read_text().splitlines():
                try:
                    if json.loads(line)['epoch'] <= self.last_epoch:
                        kept.append(line + '\n')
                except (ValueError, KeyError):
                    pass  # line cut by the crash
            log_file.write_text(''.join(kept))

    def val(self, ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)

        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return

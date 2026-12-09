"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
package integration, checkpoint resume state tracking, and test progress reporting.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import abc
import gc
import os

import pytorch_lightning as pl
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from envigraph.utils.torch_extensions import save_train_metrics
from envigraph.utils.training_callbacks import TestProgress


class BaseModel(pl.LightningModule, abc.ABC):
    def __init__(self, args):
        self.args = args
        super().__init__()

    def _init_params(self):
        """
        Apply Xavier uniform initialisation of learnable weights
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @abc.abstractmethod
    def encode_data(self, smiles) -> tuple[DataLoader, DataLoader, DataLoader]:
        raise NotImplementedError

    @abc.abstractmethod
    def encode_data_kfold(self, smiles) -> list:
        raise NotImplementedError

    @abc.abstractmethod
    def forward(self, src, trg) -> Tensor:
        raise NotImplementedError

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Called when loading a checkpoint. Use this to capture the resume point.

        For epoch-based training: uses 'epoch' from checkpoint
        For step-based training: uses 'global_step' to calculate validation intervals
        """
        if "epoch" in checkpoint:
            self._resume_start_epoch = checkpoint["epoch"] + 1
            print(f"Loaded checkpoint: epoch {checkpoint['epoch']} (zero-based)", flush=True)
        else:
            self._resume_start_epoch = 0

        if "global_step" in checkpoint:
            self._resume_global_step = checkpoint["global_step"]
            print(f"Loaded checkpoint: global_step {self._resume_global_step}", flush=True)
        else:
            self._resume_global_step = 0

    def on_fit_start(self) -> None:
        # Reset best_score to allow proper early stopping after loading pretrained weights
        # unless preserving exact resume callbacks.
        if self.trainer.early_stopping_callback is not None and not getattr(
            self.args, "_preserve_resume_callbacks", False
        ):
            if self.trainer.early_stopping_callback.mode == "max":
                self.trainer.early_stopping_callback.best_score *= 1e-10
            else:
                self.trainer.early_stopping_callback.best_score *= 1e10

        if not hasattr(self, "_resume_start_epoch"):
            self._resume_start_epoch = 0

    @abc.abstractmethod
    def x_step(self, batch: tuple[Tensor, Tensor], step_type: str, save_output: bool = False) -> Tensor:
        raise NotImplementedError

    def training_step(self, batch: tuple[Tensor, Tensor], batch_id: int) -> Tensor:
        return self.x_step(batch, "train")

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_id: int) -> Tensor:
        return self.x_step(batch, "val")

    def on_test_epoch_start(self) -> None:
        # A second test() call on the same loaded checkpoint must not append
        # predictions from the previous evaluation.
        self.model_outputs["test"] = []
        self.final_test_metrics = {}
        self._test_progress = (
            TestProgress(getattr(self.trainer, "num_test_batches", None))
            if getattr(self.trainer, "is_global_zero", True)
            else None
        )

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if self._test_progress is not None:
            self._test_progress.batch_complete()

    def on_test_end(self) -> None:
        if self._test_progress is not None:
            self._test_progress.finish()

    def on_validation_epoch_end(self) -> None:
        is_step_based = (
            self.trainer.max_steps is not None and self.trainer.max_steps > 0
        )

        if is_step_based:
            train_metrics_count = len(self.metric_history.get("loss", {}).get("train", []))
            val_metrics_count = len(self.metric_history.get("loss", {}).get("val", []))
            steps_per_epoch = {
                "train": max(1, train_metrics_count),
                "val": max(1, val_metrics_count),
                "test": 1,
            }
            x_axis_label = "Validation Interval"

            resume_global_step = getattr(self, "_resume_global_step", 0)
            val_check_interval = self.trainer.val_check_interval
            if isinstance(val_check_interval, int) and val_check_interval > 0:
                start_interval = resume_global_step // val_check_interval
            elif isinstance(val_check_interval, float) and val_check_interval > 0:
                num_batches = self.trainer.num_training_batches
                if num_batches == float("inf"):
                    num_batches = 1
                approx_steps_per_interval = int(num_batches * val_check_interval)
                start_interval = resume_global_step // max(1, approx_steps_per_interval)
            else:
                start_interval = 0
        else:
            steps_per_epoch = {
                "train": (
                    self.trainer.num_training_batches
                    if self.trainer.num_training_batches < float("inf")
                    else 1
                ),
                "val": self.trainer.num_val_batches[0],
                "test": self.trainer.num_val_batches[0],
            }
            x_axis_label = "Epoch"
            start_interval = getattr(self, "_resume_start_epoch", 0)

        if self.trainer.logger is not None and getattr(self.trainer.logger, "log_dir", None):
            metric_path = os.path.abspath(self.trainer.logger.log_dir)
            save_train_metrics(
                self.metric_history,
                metric_path,
                steps_per_epoch,
                start_epoch=start_interval,
                x_axis_label=x_axis_label,
            )

        if start_interval > 0:
            self._resume_start_epoch = 0
            self._resume_global_step = 0

        for metric in self.metric_history:
            for step_type in self.metric_history[metric]:
                self.metric_history[metric][step_type].clear()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @abc.abstractmethod
    def configure_optimizers(self):
        raise NotImplementedError

    @abc.abstractmethod
    def reset_model(self):
        raise NotImplementedError

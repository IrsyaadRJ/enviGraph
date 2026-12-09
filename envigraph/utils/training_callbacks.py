"""Training and test progress callbacks shared by pretraining scripts."""

from __future__ import annotations

import math
import os
import time
from datetime import datetime

import pytorch_lightning as pl


class TestProgress:
    """Flushed batch progress for test loops streamed through subprocess logs."""

    def __init__(self, batch_counts, interval_seconds: float = 30.0):
        counts = batch_counts if isinstance(batch_counts, (list, tuple)) else [batch_counts]
        parsed = [EpochTimerCallback._finite_int(count) for count in counts]
        self.total = sum(parsed) if parsed and all(count is not None for count in parsed) else None
        self.interval_seconds = interval_seconds
        self.started = time.perf_counter()
        self.last_report = self.started
        self.seen = 0
        print(
            f"[test] Generating predictions: 0/{self.total if self.total is not None else '?'} batches",
            flush=True,
        )

    def batch_complete(self):
        self.seen += 1
        now = time.perf_counter()
        if self.seen != 1 and self.seen != self.total and now - self.last_report < self.interval_seconds:
            return
        elapsed = now - self.started
        eta = None if self.total is None else elapsed / self.seen * max(0, self.total - self.seen)
        percentage = "" if not self.total else f" ({min(100, self.seen / self.total * 100):.1f}%)"
        print(
            f"[test] Predictions: {self.seen}/{self.total if self.total is not None else '?'} batches{percentage}; "
            f"elapsed={EpochTimerCallback._fmt_seconds(elapsed)}; "
            f"eta={EpochTimerCallback._fmt_seconds(eta)}",
            flush=True,
        )
        self.last_report = now

    def finish(self):
        print(
            f"[test] Evaluation complete; elapsed={EpochTimerCallback._fmt_seconds(time.perf_counter() - self.started)}",
            flush=True,
        )


class EpochTimerCallback(pl.Callback):
    """Print newline-based progress timing for training runs."""

    def __init__(self, batch_interval: int | None = None):
        env_interval = os.environ.get("EPOCH_TIMER_BATCH_INTERVAL", "").strip()
        if batch_interval is None and env_interval:
            batch_interval = int(env_interval)
        self.batch_interval = batch_interval if batch_interval is not None else 1000
        self.train_start = None
        self.epoch_start = None
        self.validation_start = None
        self.epoch_durations = []

    @staticmethod
    def _fmt_seconds(seconds: float | None) -> str:
        if seconds is None or math.isinf(seconds) or math.isnan(seconds):
            return "unknown"
        seconds = int(max(0, seconds))
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours}h {minutes}m {secs}s"
        if minutes:
            return f"{minutes}m {secs}s"
        return f"{secs}s"

    @staticmethod
    def _finite_int(value):
        try:
            if value is None or value == float("inf"):
                return None
            value = int(value)
            return value if value >= 0 else None
        except (TypeError, OverflowError, ValueError):
            return None

    def _num_train_batches(self, trainer: pl.Trainer):
        return self._finite_int(getattr(trainer, "num_training_batches", None))

    def _max_epochs(self, trainer: pl.Trainer):
        return self._finite_int(getattr(trainer, "max_epochs", None))

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.train_start = time.perf_counter()
        max_epochs = self._max_epochs(trainer)
        max_steps = self._finite_int(getattr(trainer, "max_steps", None))
        print(
            f"[timer] Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"(max_epochs={max_epochs if max_epochs is not None else 'unknown'}, "
            f"max_steps={max_steps if max_steps is not None else 'not set'}, "
            f"batch_interval={self.batch_interval})",
            flush=True,
        )

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.epoch_start = time.perf_counter()
        total_batches = self._num_train_batches(trainer)
        max_epochs = self._max_epochs(trainer)
        epoch_label = trainer.current_epoch + 1
        total_label = max_epochs if max_epochs is not None else "?"
        batch_label = total_batches if total_batches is not None else "?"
        print(
            f"[timer] Epoch {epoch_label}/{total_label} started "
            f"(train_batches={batch_label}, global_step={trainer.global_step})",
            flush=True,
        )

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        if self.epoch_start is None or self.batch_interval <= 0:
            return
        total_batches = self._num_train_batches(trainer)
        seen = batch_idx + 1
        is_interval = seen % self.batch_interval == 0
        is_last = total_batches is not None and seen == total_batches
        if not is_interval and not is_last:
            return

        elapsed = time.perf_counter() - self.epoch_start
        eta = None
        if total_batches is not None and seen > 0:
            eta = (elapsed / seen) * max(0, total_batches - seen)
        total_label = total_batches if total_batches is not None else "?"
        print(
            f"[timer] Epoch {trainer.current_epoch + 1} batch {seen}/{total_label} "
            f"elapsed={self._fmt_seconds(elapsed)} eta_epoch={self._fmt_seconds(eta)} "
            f"global_step={trainer.global_step}",
            flush=True,
        )

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.epoch_start is None:
            return
        duration = time.perf_counter() - self.epoch_start
        self.epoch_durations.append(duration)
        max_epochs = self._max_epochs(trainer)
        remaining = None
        if max_epochs is not None:
            remaining_epochs = max(0, max_epochs - (trainer.current_epoch + 1))
            avg_epoch = sum(self.epoch_durations) / len(self.epoch_durations)
            remaining = avg_epoch * remaining_epochs
        print(
            f"[timer] Epoch {trainer.current_epoch + 1} train phase finished in "
            f"{self._fmt_seconds(duration)}; eta_training={self._fmt_seconds(remaining)}",
            flush=True,
        )

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        self.validation_start = time.perf_counter()

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if getattr(trainer, "sanity_checking", False) or self.validation_start is None:
            return
        duration = time.perf_counter() - self.validation_start
        print(
            f"[timer] Epoch {trainer.current_epoch + 1} validation finished in "
            f"{self._fmt_seconds(duration)}",
            flush=True,
        )
        self.validation_start = None

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        total = None if self.train_start is None else time.perf_counter() - self.train_start
        print(f"[timer] Training ended; total_elapsed={self._fmt_seconds(total)}", flush=True)

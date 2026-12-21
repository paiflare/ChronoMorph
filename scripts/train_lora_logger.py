import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import time

class TrainingLogger:
    def __init__(self, window_size):
        if window_size <= 0:
            raise ValueError("размер окна не может быть меньше 1")
        self.window_size: int = window_size
        self.loss_history: list[float] = []
        self.avg_loss_history = []
        self.steps: list[int] = []
        self.start_time = time.perf_counter()
        self.last_step_time = self.start_time
        self.step_time_history: list[float] = []
        self.total_time_history: list[float] = []

    def update(self, step, loss):
        current_time = time.perf_counter()
        time_current_step = current_time - self.last_step_time
        train_time = current_time - self.start_time
        self.step_time_history.append(time_current_step)
        self.total_time_history.append(train_time)
        self.last_step_time = current_time
        self.steps.append(step)
        self.loss_history.append(loss)
        self.avg_loss_history.append(np.mean(self.loss_history[-self.window_size:]))

    def get_avg_loss(self) -> float:
        if len(self.avg_loss_history) == 0:
            raise ValueError("История лосса пустая, сначала запустите обучение")
        return self.avg_loss_history[-1]

    def save_csv(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "loss.csv", "w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["Steps", "Loss", "Avg loss", "Step time", "Elapsed time"])
            writer.writerows(zip(
                self.steps, self.loss_history, self.avg_loss_history,
                self.step_time_history, self.total_time_history))

    def plot_loss(self, output_dir: Path):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(self.steps, self.loss_history, label="Raw loss")
        ax.plot(self.steps, self.avg_loss_history, label="Average loss")
        ax.set_xlabel("Training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("LoRA Training Loss")
        ax.grid(visible=True, alpha=0.3, linestyle="--")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "loss.png", dpi=200)
        plt.close(fig)
    def get_total_time(self) -> float:
        return self.total_time_history[-1]
    def format_time(self, time: float) -> str:
        hours = int(time // 3600)
        minutes = int((time % 3600) // 60)
        seconds = int(time % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def print_summary(self):
        if len(self.loss_history) <= 0:
            print("Данные отсутствуют")
            return
        total_steps = len(self.loss_history)
        min_loss = np.min(self.loss_history)
        max_loss = np.max(self.loss_history)
        mean_loss = np.mean(self.loss_history)
        std_loss = np.std(self.loss_history)
        first_avg = np.mean(self.loss_history[:self.window_size])
        last_avg = np.mean(self.loss_history[-self.window_size:])
        loss_reduction = ((first_avg - last_avg) / first_avg) * 100 if first_avg > 0 else 0.0
        total_time = self.total_time_history[-1]
        avg_step_time = np.mean(self.step_time_history)
        steps_per_sec = total_steps / total_time if total_time > 0 else 0.0
        print(f"""
========================================
          LoRA TRAINING SUMMARY
========================================
Total steps:           {total_steps}
Training time:         {self.format_time(total_time)}
Average step time:     {avg_step_time:.3f} sec
Training speed:        {steps_per_sec:.3f} it/s
       

Minimum loss:          {min_loss:.6f}
Maximum loss:          {max_loss:.6f}
Mean loss:             {mean_loss:.6f}
Standard deviation:    {std_loss:.6f}

First {self.window_size} avg loss:     {first_avg:.6f}
Last {self.window_size} avg loss:      {last_avg:.6f}
Loss reduction:          {loss_reduction:.2f}%
========================================
        """)

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


class TrainingLogger:
    def __init__(self, window_size):
        if window_size <= 0:
            raise ValueError("размер окна не может быть меньше 1")
        self.window_size:int = window_size
        self.loss_history:list[float] = []
        self.avg_loss_history = []
        self.steps:list[int] = []

    def update(self, step, loss):
        self.steps.append(step)
        self.loss_history.append(loss)
        self.avg_loss_history.append(np.mean(self.loss_history[-self.window_size:]))

    def get_avg_loss(self) -> float:
        if len(self.avg_loss_history) == 0:
            raise ValueError("История лосса пустая, сначала запустите обучение")
        return self.avg_loss_history[-1]
    def save_csv(self, output_dir:Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "loss.csv", "w",newline="",encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["Steps", "Loss","Avg loss"])
            writer.writerows(zip(self.steps,self.loss_history,self.avg_loss_history))


    def plot_loss(self, output_dir:Path):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig,ax = plt.subplots(figsize=(14,7))
        ax.plot(self.steps, self.loss_history, label="Raw loss")
        ax.plot(self.steps, self.avg_loss_history, label="Average loss")
        ax.set_xlabel("Training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("LoRA Training Loss")
        ax.grid(visible=True,alpha=0.3,linestyle="--")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "loss.png",dpi=200)
        plt.close(fig)

    def print_summary(self):
        if len(self.loss_history) <= 0:
            print("Данные отсутствуют")
            return
        total_steps = len(self.loss_history)
        min_loss = np.min(self.loss_history)
        max_loss = np.max(self.loss_history)
        mean_loss = np.mean(self.loss_history)
        std_loss = np.std(self.loss_history)
        first_avg =np.mean(self.loss_history[:self.window_size])
        last_avg =np.mean(self.loss_history[-self.window_size:])
        loss_reduction = ((first_avg - last_avg) / first_avg) * 100 if first_avg > 0 else 0.0
        print(f"""
========================================
          LoRA TRAINING SUMMARY
========================================
Total steps:              {total_steps}

Minimum loss:          {min_loss:.6f}
Maximum loss:          {max_loss:.6f}
Mean loss:             {mean_loss:.6f}
Standard deviation:    {std_loss:.6f}

First {self.window_size} avg loss:     {first_avg:.6f}
Last {self.window_size} avg loss:      {last_avg:.6f}
Loss reduction:          {loss_reduction:.2f}%
========================================
        """)
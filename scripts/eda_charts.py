"""
Save a few simple EDA charts used in the README.
"""

############## Imports #################
import os
import warnings
warnings.filterwarnings('ignore')

# Keep matplotlib cache inside the repo so the script runs in restricted environments
os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.getcwd(), '.mplconfig'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

############## Data Files #############
INPUT_PATH = os.path.join(os.getcwd(), "data", "ny_hmda_2015.csv")
OUTPUT_DIR = os.path.join(os.getcwd(), "docs", "images")

############## Helpers ################
def load_modeling_frame(path: str) -> pd.DataFrame:
  """Same approval/denial definition as feature engineering (drop action_taken 4, 5, 6)."""
  df = pd.read_csv(path, low_memory=False, usecols=[
    'action_taken', 'applicant_income_000s', 'loan_amount_000s',
  ])
  df = df[~df['action_taken'].isin([4, 5, 6])].copy()
  df['is_approved'] = df['action_taken'].isin([1, 2]).astype(int)
  return df

def save_class_balance(df: pd.DataFrame, out_path: str) -> None:
  counts = df['is_approved'].value_counts().reindex([1, 0])
  labels = ['Approved', 'Denied']
  values = counts.to_numpy()
  pct = 100 * values / values.sum()

  fig, ax = plt.subplots(figsize=(6, 4))
  bars = ax.bar(labels, values, color=['#4C78A8', '#F58518'])
  ax.set_ylabel('Applications')
  ax.set_title('Class balance after filtering (approve vs deny)')
  for bar, p in zip(bars, pct):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f'{p:.0f}%', ha='center', va='bottom')
  fig.tight_layout()
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f'Saved {out_path}')

def save_income_distribution(df: pd.DataFrame, out_path: str) -> None:
  income = df['applicant_income_000s'].dropna()
  # Cap display at the 99th percentile so top-coded extremes don't flatten the plot
  hi = income.quantile(0.99)
  income = income[income <= hi]

  fig, ax = plt.subplots(figsize=(6, 4))
  ax.hist(income, bins=40, color='#4C78A8', edgecolor='white')
  ax.set_xlabel('Applicant income ($000s)')
  ax.set_ylabel('Applications')
  ax.set_title('Applicant income distribution (capped at 99th percentile)')
  fig.tight_layout()
  fig.savefig(out_path, dpi=150)
  plt.close(fig)
  print(f'Saved {out_path}')

############## Entry Point #############
if __name__ == "__main__":
  os.makedirs(OUTPUT_DIR, exist_ok=True)
  df = load_modeling_frame(INPUT_PATH)
  print('Rows used for EDA charts:', len(df))

  save_class_balance(df, os.path.join(OUTPUT_DIR, 'class_balance.png'))
  save_income_distribution(df, os.path.join(OUTPUT_DIR, 'income_distribution.png'))

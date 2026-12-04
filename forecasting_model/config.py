"""Final configurations selected in the original validation experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
CHECKPOINT_DIR = ROOT / 'checkpoints'
OUTPUT_DIR = ROOT / 'results'
SEED = 42
HORIZON = 12
WARMUP = SEASONAL_PERIOD = 288
BATCH_SIZE = 128
EPOCHS = 60
LEARNING_RATE = 0.001
PATIENCE = 10
GROUPS = ('api', 'conv')
TARGETS = ('requests', 'input_tokens', 'output_tokens')
TARGET_COLUMNS = {g: [f'{g}_req_total', f'{g}_in_tok', f'{g}_out_tok'] for g in GROUPS}
MODELS = {
    'lstm': dict(lookback=72, hidden_size=32, dropout=0.1, layers=2, transform='standard', parameters=14372),
    'nbeats': dict(lookback=12, hidden_size=64, dropout=0.1, blocks=3, fc_layers=4, transform='log1p', parameters=56244),
}

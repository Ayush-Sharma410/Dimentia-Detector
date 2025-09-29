import os
from dataclasses import dataclass
from typing import Dict

import yaml


@dataclass
class ProjectConfig:
    output_dir: str


@dataclass
class DataConfig:
    text_csv: str
    audio_npz: str
    label_map: Dict[str, int]
    max_windows: int


@dataclass
class TextModelConfig:
    model_name: str
    max_length: int
    num_labels: int
    folds: int
    epochs: int
    batch_size: int


@dataclass
class FusionModelConfig:
    text_dim: int
    audio_dim: int
    audio_timesteps: int
    hidden_dim: int
    lstm_hidden_dim: int
    num_classes: int
    attn_heads: int
    dropout_text: float
    dropout_audio: float
    embedding_noise: float


@dataclass
class TrainConfig:
    epochs: int
    patience: int
    batch_size: int
    lr: float
    weight_decay: float
    label_smoothing: float


@dataclass
class AppConfig:
    project: ProjectConfig
    data: DataConfig
    text_model: TextModelConfig
    fusion_model: FusionModelConfig
    train: TrainConfig


def load_config(path: str) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project = ProjectConfig(**cfg["project"])
    data = DataConfig(**cfg["data"])
    text_model = TextModelConfig(**cfg["text_model"])
    fusion_model = FusionModelConfig(**cfg["fusion_model"])
    train = TrainConfig(**cfg["train"])

    # Expand relative paths relative to repo root
    root = os.path.dirname(os.path.dirname(__file__))
    data.text_csv = os.path.join(root, data.text_csv)
    data.audio_npz = os.path.join(root, data.audio_npz)
    project.output_dir = os.path.join(root, project.output_dir)
    os.makedirs(project.output_dir, exist_ok=True)

    return AppConfig(
        project=project,
        data=data,
        text_model=text_model,
        fusion_model=fusion_model,
        train=train,
    )




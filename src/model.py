import torch
import torch.nn as nn


class AttentionFusionBiLSTM(nn.Module):
    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 148,
        audio_timesteps: int = 93,
        hidden_dim: int = 128,
        lstm_hidden_dim: int = 64,
        num_classes: int = 2,
        attn_heads: int = 8,
        dropout_text: float = 0.1,
        dropout_audio: float = 0.1,
        embedding_noise: float = 0.0,
    ) -> None:
        super().__init__()

        self.text_proj = nn.Sequential(
            nn.Dropout(dropout_text),
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.audio_window_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
        )

        self.text_bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )

        self.audio_bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_audio,
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=lstm_hidden_dim * 2,
            num_heads=attn_heads,
            batch_first=True,
            dropout=0.2,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 4, lstm_hidden_dim),
            nn.GELU(),
            nn.Linear(lstm_hidden_dim, num_classes),
        )

        self.embedding_noise = embedding_noise

    def forward(self, text_feats: torch.Tensor, audio_feats: torch.Tensor) -> torch.Tensor:
        # text_feats: [B, text_dim]
        # audio_feats: [B, windows, timesteps, feat_dim]
        if self.training and self.embedding_noise > 0:
            text_feats = text_feats + torch.randn_like(text_feats) * self.embedding_noise

        batch, windows, timesteps, feat_dim = audio_feats.shape

        # Audio path
        audio_proj = self.audio_window_proj(audio_feats)  # [B, W, T, hidden]
        audio_flat = audio_proj.view(batch * windows, timesteps, -1)  # [B*W, T, hidden]
        audio_out, _ = self.audio_bilstm(audio_flat)  # [B*W, T, 2*H]
        audio_out = audio_out.view(batch, windows, timesteps, -1)
        audio_pooled = audio_out.mean(dim=2)  # [B, W, 2*H]

        # Text path (fix: ensure sequence dimension for LSTM)
        text_proj = self.text_proj(text_feats)  # [B, hidden]
        text_seq = text_proj.unsqueeze(1)  # [B, 1, hidden]
        text_out, _ = self.text_bilstm(text_seq)  # [B, 1, 2*H]

        # Cross attention: query=text, key/value=audio windows
        attended, _ = self.cross_attn(query=text_out, key=audio_pooled, value=audio_pooled)

        combined = torch.cat([
            attended.mean(dim=1),  # [B, 2*H]
            text_out.mean(dim=1),  # [B, 2*H]
        ], dim=1)  # [B, 4*H]

        return self.classifier(combined)



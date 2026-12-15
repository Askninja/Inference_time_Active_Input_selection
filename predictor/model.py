import math

import torch
import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, n_actions, slots, n_vitals, n_static, n_out, d=192, layers=3, heads=4, ff=384, dropout=0.1):
        super().__init__()
        fin = 4 * slots
        self.act_w = nn.Parameter(torch.randn(n_actions, fin, d) / math.sqrt(fin))
        self.act_b = nn.Parameter(torch.zeros(n_actions, d))
        self.act_emb = nn.Embedding(n_actions, d)
        self.free_emb = nn.Embedding(2, d)
        self.age = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.static = nn.Sequential(nn.Linear(n_static, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.gru = nn.GRU(2 * n_vitals, d, batch_first=True)
        self.time = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Embedding(5, d)  # 0 cls, 1 static, 2 vitals, 3 time, 4 result
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def embed_fixed(self, b):
        """CLS, static, vitals (GRU state at the last hour < t), time: [B, K, 4, d]."""
        B, K = b["t_end"].shape
        gru_out, _ = self.gru(b["vitals"])                                                # [B, 48, d]
        vi = (torch.ceil(b["t_end"]) - 1).clamp(0, gru_out.shape[1] - 1).long()           # last hour < t
        vit = torch.gather(gru_out, 1, vi[..., None].expand(-1, -1, gru_out.shape[2]))    # [B, K, d]
        st = self.static(b["static"])[:, None].expand(-1, K, -1)
        tm = self.time(b["t_end"][..., None] / 48.0)
        return torch.stack([self.cls.expand(B, K, -1) + self.type_emb.weight[0], st + self.type_emb.weight[1],
                            vit + self.type_emb.weight[2], tm + self.type_emb.weight[3]], dim=2)

    def embed_tokens(self, feats, action, free, hour, t_end):
        """feats [B, T, 4S], action/free/hour [B, T], t_end [B, K] -> result tokens [B, K, T, d]."""
        a = action.clamp(min=0)
        tok = torch.einsum("btf,btfd->btd", feats, self.act_w[a]) + self.act_b[a]
        tok = tok + self.act_emb(a) + self.free_emb(free.clamp(min=0)) + self.type_emb.weight[4]
        age = (t_end[:, :, None] - hour[:, None, :]).clamp(min=0)                         # [B, K, T]
        return tok[:, None] + self.age(torch.log1p(age)[..., None] / 4)

    def encode(self, x, pad):
        """x [N, L, d] (4 fixed tokens first), pad [N, L] True = absent -> hidden states [N, L, d]."""
        return self.encoder(x, src_key_padding_mask=pad)

    def head_out(self, h):
        return self.head(self.norm(h[:, 0]))

    def forward(self, b, visible):
        """b: batch dict; visible: [B, K, T] bool, which result tokens are present at each prediction time.
        Returns logits [B, K, n_out]."""
        B, T, _ = b["tok_feats"].shape
        K = b["t_end"].shape[1]
        tok = self.embed_tokens(b["tok_feats"], b["tok_action"], b["tok_free"], b["tok_hour"], b["t_end"])
        x = torch.cat([self.embed_fixed(b), tok], dim=2).reshape(B * K, 4 + T, -1)
        pad = torch.cat([torch.zeros(B, K, 4, dtype=torch.bool, device=x.device), ~visible], dim=2).reshape(B * K, -1)
        return self.head_out(self.encode(x, pad)).reshape(B, K, -1)

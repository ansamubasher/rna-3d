import math, numpy as np, torch, torch.nn as nn

PAD_ID = 0
NUC = {"A": 1, "C": 2, "G": 3, "U": 4}
LETTERS = "ABCDEFGHIJKLMNOPQRST"
BASE_NUM = {"A": 0, "C": 1, "G": 2, "U": 3}

class TokenPredictor(nn.Module):
    def __init__(self, n_classes=20, d_model=128, n_heads=4, n_layers=4,
                 conv_layers=2, kernel=5, dropout=0.2, max_len=512):
        super().__init__()
        self.embed = nn.Embedding(5, d_model, padding_idx=PAD_ID)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2),
                          nn.GELU(), nn.Dropout(dropout))
            for _ in range(conv_layers)])
        self.conv_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=4 * d_model,
                                           dropout=dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, X, mask):
        h = self.embed(X) + self.pe[: X.size(1)]
        c = h.transpose(1, 2)
        for conv in self.convs:
            c = c + conv(c)
        h = self.conv_norm(c.transpose(1, 2))
        h = h * mask.unsqueeze(-1)
        h = self.transformer(h, src_key_padding_mask=~mask)
        return self.head(self.norm(h))

def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device)
    c = ck["cfg"]
    m = TokenPredictor(d_model=c["d_model"], n_heads=c["n_heads"], n_layers=c["n_layers"],
                       conv_layers=c["conv_layers"], dropout=0.0).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, device

def predict(model, device, sequence):
    seq = sequence.upper().replace("T", "U")
    bad = set(seq) - set(NUC)
    if bad:
        raise ValueError(f"Unsupported letters: {bad}")
    if len(seq) > 512:
        raise ValueError("Sequence longer than 512 nt is not supported")
    x = torch.tensor([[NUC[c] for c in seq]], device=device)
    m = torch.ones_like(x, dtype=torch.bool)
    with torch.no_grad():
        probs = torch.softmax(model(x, m).float(), -1)[0].cpu().numpy()
    top = probs.argmax(1)
    return {"rs20": "".join(LETTERS[t] for t in top),
            "rs80": [int(t) * 4 + BASE_NUM[c] for t, c in zip(top, seq)],
            "top3": ["".join(LETTERS[j] for j in np.argsort(-p)[:3]) for p in probs],
            "probs": probs}

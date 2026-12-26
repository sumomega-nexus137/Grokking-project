"""
P1 — Grokking: does a memorized model start to GENERALIZE when you compress it?

Phase 1 (this file): train a 1-layer transformer on modular addition (a + b mod p).
Log train/val accuracy and save checkpoints, so we can grab the
"memorized but NOT generalizing" checkpoint for the compression test (Phase 2).

Runs on Kaggle T4 or your RTX 3050 — the model is tiny (<1 GB VRAM).
How to run:
    - Colab/Kaggle: put this in a cell and run, OR  !python p1_grokking_phase1.py
    - Local:        python p1_grokking_phase1.py
Watch the printout: train_acc climbs to ~1.0 fast while val_acc stays low
(= MEMORIZATION). Much later val_acc suddenly jumps to ~1.0 (= GROKKING).
"""
import os, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F

# ---------------- config ----------------
p            = 113          # modulus (vocab of numbers is 0..p-1)
d_model      = 128
n_heads      = 4
d_head       = 32
d_mlp        = 512
n_layers     = 1
n_ctx        = 3            # token sequence is [a, b, "="]
train_frac   = 0.3          # small train fraction -> model memorizes first
lr           = 1e-3
weight_decay = 1.0          # strong weight decay is what makes grokking happen
num_epochs   = 30000
ckpt_every   = 500
seed         = 0
device = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs('checkpoints', exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed)

# ---------------- data ----------------
EQ = p  # id of the "=" token (numbers take ids 0..p-1, so "=" is p)
pairs   = torch.tensor([(a, b) for a in range(p) for b in range(p)], dtype=torch.long)
inputs  = torch.stack([pairs[:, 0], pairs[:, 1],
                       torch.full((pairs.shape[0],), EQ)], dim=1)   # [N, 3]
targets = (pairs[:, 0] + pairs[:, 1]) % p                           # [N]

g = torch.Generator().manual_seed(seed)
perm = torch.randperm(inputs.shape[0], generator=g)
n_train = int(train_frac * inputs.shape[0])
train_idx, val_idx = perm[:n_train], perm[n_train:]
train_x, train_y = inputs[train_idx].to(device), targets[train_idx].to(device)
val_x,   val_y   = inputs[val_idx].to(device),   targets[val_idx].to(device)

# ---------------- model (plain 1-layer transformer, no LayerNorm) ----------------
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.Wq = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.Wk = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.Wv = nn.Linear(d_model, n_heads * d_head, bias=False)
        self.Wo = nn.Linear(n_heads * d_head, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.Wq(x).view(B, T, n_heads, d_head).transpose(1, 2)
        k = self.Wk(x).view(B, T, n_heads, d_head).transpose(1, 2)
        v = self.Wv(x).view(B, T, n_heads, d_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (d_head ** 0.5)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float('-inf')).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, n_heads * d_head)
        return self.Wo(out)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.mlp  = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(),
                                  nn.Linear(d_mlp, d_model))
    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed   = nn.Embedding(p + 1, d_model)
        self.pos     = nn.Parameter(torch.randn(n_ctx, d_model) / np.sqrt(d_model))
        self.blocks  = nn.ModuleList([Block() for _ in range(n_layers)])
        self.unembed = nn.Linear(d_model, p, bias=False)
    def forward(self, x):
        h = self.embed(x) + self.pos
        for b in self.blocks:
            h = b(h)
        return self.unembed(h[:, -1, :])   # logits at the "=" position -> [B, p]

model = Transformer().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=lr,
                        weight_decay=weight_decay, betas=(0.9, 0.98))

@torch.no_grad()
def accuracy(x, y):
    return (model(x).argmax(-1) == y).float().mean().item()

# ---------------- train (full batch) ----------------
print(f"device={device}  train={n_train}  val={inputs.shape[0]-n_train}")
log = []
for epoch in range(num_epochs + 1):
    model.train()
    loss = F.cross_entropy(model(train_x), train_y)
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % ckpt_every == 0:
        tr, va = accuracy(train_x, train_y), accuracy(val_x, val_y)
        print(f"ep {epoch:6d}  loss {loss.item():.4f}  train_acc {tr:.3f}  val_acc {va:.3f}")
        log.append((epoch, loss.item(), tr, va))
        torch.save(model.state_dict(), f"checkpoints/grok_{epoch:06d}.pt")

np.save("checkpoints/log.npy", np.array(log))
print("\nDone. For Phase 2 pick a checkpoint where train_acc is ~1.0 but val_acc is still LOW")
print("(that is the 'memorized, not generalizing' model we will compress).")

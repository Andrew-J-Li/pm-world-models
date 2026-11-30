"""JEPA world model over play sequences, with the anti-collapse variants we ablate.

Variants (`reg`):
  ema     - target encoder is an EMA copy of the context encoder, stop-gradient (I-JEPA/V-JEPA)
  vicreg  - shared encoder, gradients through both sides, VICReg variance + covariance terms
  sigreg  - shared encoder, end-to-end, SIGReg isotropic-Gaussian regularizer (LeJEPA / LeWorldModel)
  none    - shared encoder, end-to-end, no regularizer (expected to collapse; control)

Predictor input: z_t (+ horizon embedding k, + optional action embedding a_t).
Target: z_{t+k} for k sampled from HORIZONS.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .seq import LOC_VOCAB, PASS_LEN_VOCAB, PLAY_TYPE_VOCAB, RUN_GAP_VOCAB, STATE_COLS

HORIZONS = [1, 2, 4, 8, 16, 32]


class PlayEncoder(nn.Module):
    """Causal transformer: token t = state_t + outcome/players of play t-1 + teams."""

    def __init__(self, n_players, n_teams, d=256, layers=4, heads=4, max_len=224,
                 use_players=True, dropout=0.1, use_teams=True, no_vegas=False, n_extra=0, arch="tf", window=0):
        super().__init__()
        # D67 history ablation: "tf" = causal transformer (default); "window" = MLP on the last
        # window+1 tokens (window=0: this play only, no history); "gru" = 2-layer GRU over the game
        self.arch, self.window = arch, window
        self.use_players, self.use_teams = use_players, use_teams
        # D58: no market information. Spread/total columns are zeroed inside the encoder,
        # so every script that loads a no-Vegas checkpoint feeds it exactly its training inputs
        keep = torch.ones(len(STATE_COLS))
        if no_vegas:
            keep[STATE_COLS.index("spread_line")] = 0
            keep[STATE_COLS.index("total_line")] = 0
        self.register_buffer("state_keep", keep, persistent=False)  # old checkpoints load unchanged
        self.n_extra = n_extra
        if n_extra:  # per-play causal extras (clock state, Elo / team / active-QB diffs)
            self.extra = nn.Linear(n_extra, d)
        self.state = nn.Linear(len(STATE_COLS), d)
        self.prev_num = nn.Linear(7, d)
        self.e_type = nn.Embedding(len(PLAY_TYPE_VOCAB), d)
        self.e_gap = nn.Embedding(len(RUN_GAP_VOCAB), d)
        self.e_loc = nn.Embedding(len(LOC_VOCAB), d)
        self.e_len = nn.Embedding(len(PASS_LEN_VOCAB), d)
        self.e_player = nn.Embedding(n_players, d, padding_idx=0)
        self.e_team = nn.Embedding(n_teams, d)
        self.e_pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        if arch == "tf":
            self.tf = nn.TransformerEncoder(layer, layers)
        elif arch == "window":
            self.win_mlp = nn.Sequential(nn.Linear((window + 1) * d, 4 * d), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        elif arch == "gru":
            self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=dropout)
        else:
            raise ValueError(arch)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))
        for m in self.modules():  # GPT-style small init so embeddings don't swamp the state signal
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def forward(self, b):
        x = (self.state(b["state"] * self.state_keep) + self.prev_num(b["prev_num"])
             + self.e_type(b["prev_cat"][..., 0]) + self.e_gap(b["prev_cat"][..., 1])
             + self.e_loc(b["prev_cat"][..., 2]) + self.e_len(b["prev_cat"][..., 3]))
        if self.n_extra:
            x = x + self.extra(b["xstate"].float())
        if self.use_teams:  # S1 ablation: identity shortcut on/off
            x = x + self.e_team(b["teams"][:, 0])[:, None] - self.e_team(b["teams"][:, 1])[:, None]
        if self.use_players:
            x = x + self.e_player(b["prev_players"]).sum(-2)
        T = x.shape[1]
        x = x + self.e_pos(torch.arange(T, device=x.device))[None]
        if self.arch == "tf":
            h = self.tf(x, mask=self.causal[:T, :T], src_key_padding_mask=~b["mask"], is_causal=True)
        elif self.arch == "window":  # causal by construction: token t sees only tokens t-window..t
            x = x * b["mask"][..., None]
            lags = [x] + [nn.functional.pad(x, (0, 0, j, 0))[:, :T] for j in range(1, self.window + 1)]
            h = self.win_mlp(torch.cat(lags, -1))
        else:  # GRU is causal; padding sits at the end of each game so it can't affect earlier plays
            h, _ = self.gru(x)
        return self.norm(h)


class Predictor(nn.Module):
    def __init__(self, n_players, d=256, hidden=1024, action=False):
        super().__init__()
        self.action = action
        self.e_k = nn.Embedding(len(HORIZONS), d)
        if action:
            self.a_type = nn.Embedding(len(PLAY_TYPE_VOCAB), d)
            self.a_gap = nn.Embedding(len(RUN_GAP_VOCAB), d)
            self.a_loc = nn.Embedding(len(LOC_VOCAB), d)
            self.a_len = nn.Embedding(len(PASS_LEN_VOCAB), d)
            self.a_sg = nn.Embedding(2, d)
            self.a_player = nn.Embedding(n_players, d, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, d))

    def act_embed(self, act_cat, act_players):
        return (self.a_type(act_cat[..., 0]) + self.a_gap(act_cat[..., 1])
                + self.a_loc(act_cat[..., 2]) + self.a_len(act_cat[..., 3])
                + self.a_sg(act_cat[..., 4].clamp(0, 1)) + self.a_player(act_players).sum(-2))

    def forward(self, z, k_idx, act_cat=None, act_players=None):
        h = z + self.e_k(k_idx)
        if self.action:
            h = h + self.act_embed(act_cat, act_players)
        return z + self.net(h)  # residual: predict the change in latent state


class MDNPredictor(Predictor):
    """S2: mixture of K diagonal Gaussians over z_{t+k} (stochastic world model)."""

    def __init__(self, n_players, d=256, hidden=1024, action=False, K=8):
        super().__init__(n_players, d, hidden, action)
        self.K, self.d = K, d
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, K * (2 * d + 1))

    def forward(self, z, k_idx, act_cat=None, act_players=None):
        h = z + self.e_k(k_idx)
        if self.action:
            h = h + self.act_embed(act_cat, act_players)
        o = self.head(self.net(h))
        K, d = self.K, self.d
        mu = z[..., None, :] + o[..., :K * d].unflatten(-1, (K, d))
        logvar = o[..., K * d:2 * K * d].unflatten(-1, (K, d)).clamp(-10, 2)
        logit = o[..., 2 * K * d:]
        return mu, logvar, logit

    @torch.no_grad()
    def sample(self, z, k_idx, act_cat=None, act_players=None, n=64):
        mu, logvar, logit = self.forward(z, k_idx, act_cat, act_players)
        comp = torch.distributions.Categorical(logits=logit).sample((n,))       # n x ...
        idx = comp[..., None, None].expand(*comp.shape, 1, mu.shape[-1])
        m = torch.gather(mu.expand(n, *mu.shape), -2, idx).squeeze(-2)
        s = torch.gather((0.5 * logvar).exp().expand(n, *mu.shape), -2, idx).squeeze(-2)
        return m + s * torch.randn_like(m)

    def mean(self, z, k_idx, act_cat=None, act_players=None):
        mu, _, logit = self.forward(z, k_idx, act_cat, act_players)
        return (logit.softmax(-1)[..., None] * mu).sum(-2)


def mdn_nll(mu, logvar, logit, target):
    """Per-token NLL of target under the mixture, divided by D."""
    t = target[..., None, :]
    lp = -0.5 * (((t - mu) ** 2) * torch.exp(-logvar) + logvar + math.log(2 * math.pi)).sum(-1)
    return -(torch.logsumexp(logit.log_softmax(-1) + lp, -1)) / mu.shape[-1]


# ---------------- regularizers ----------------

def vicreg_terms(z, gamma=1.0, eps=1e-4):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    var = Fn.relu(gamma - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / z.shape[1]


def sigreg(z, n_proj=256, knots=17, t_max=3.0, symmetric=False):
    """SIGReg (LeJEPA): Epps-Pulley statistic on random 1-D projections, comparing each
    projection's empirical characteristic function to the standard normal's."""
    N, D = z.shape
    u = torch.randn(D, n_proj, device=z.device)
    u = u / u.norm(dim=0, keepdim=True)
    p = z @ u                                            # N x P
    # v1: half-line [0, t_max] (integrand is even). Reference (D44): symmetric [-5, 5].
    t = (torch.linspace(-t_max, t_max, knots, device=z.device) if symmetric
         else torch.linspace(0, t_max, knots, device=z.device))
    tp = p[..., None] * t                                # N x P x K
    re, im = torch.cos(tp).mean(0), torch.sin(tp).mean(0)  # P x K
    target = torch.exp(-0.5 * t ** 2)
    w = torch.exp(-0.5 * t ** 2)
    err = ((re - target) ** 2 + im ** 2) * w
    return torch.trapezoid(err, t, dim=-1).mean() * N


# ---------------- collapse / representation metrics ----------------

@torch.no_grad()
def rep_metrics(z):
    """z: N x D (valid tokens). Effective rank (RankMe), per-dim std stats, isotropy."""
    z = z.float()
    zc = z - z.mean(0)
    s = torch.linalg.svdvals(zc / math.sqrt(max(len(z) - 1, 1)))
    p = s / s.sum()
    rankme = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    std = zc.std(0)
    return {"rankme": rankme, "rankme_frac": rankme / z.shape[1],
            "std_mean": std.mean().item(), "std_min": std.min().item(),
            "dead_dims": int((std < 1e-3).sum().item()),
            "top1_sv_share": (s[0] ** 2 / (s ** 2).sum()).item(),
            "sigreg_stat": sigreg(zc / (std + 1e-6), n_proj=128).item() / len(z)}


class JEPA(nn.Module):
    def __init__(self, n_players, n_teams, reg="sigreg", d=256, layers=4, heads=4,
                 action=False, use_players=True, ema=0.996, lam=1.0, horizons=None,
                 use_teams=True, mdn=0, sigreg_ref=False, no_vegas=False, n_extra=0):
        super().__init__()
        self.reg, self.ema_m, self.lam = reg, ema, lam
        # subset of HORIZONS used as training targets (ablation: [1] = next play only)
        self.k_choices = torch.tensor([HORIZONS.index(k) for k in (horizons or HORIZONS)])
        self.enc = PlayEncoder(n_players, n_teams, d, layers, heads, use_players=use_players,
                               use_teams=use_teams, no_vegas=no_vegas, n_extra=n_extra)
        self.mdn = mdn
        self.sigreg_ref = sigreg_ref  # D44: LeJEPA reference form
        self.pred = MDNPredictor(n_players, d, action=action, K=mdn) if mdn else Predictor(n_players, d, action=action)
        if reg == "ema":
            self.tgt = copy.deepcopy(self.enc)
            for q in self.tgt.parameters():
                q.requires_grad_(False)

    @torch.no_grad()
    def update_ema(self):
        if self.reg == "ema":
            for q, p in zip(self.tgt.parameters(), self.enc.parameters()):
                q.mul_(self.ema_m).add_(p.detach(), alpha=1 - self.ema_m)

    def loss(self, b):
        z = self.enc(b)                                    # B x T x D
        zt = self.tgt(b) if self.reg == "ema" else z       # targets
        B, T, D = z.shape
        kc = self.k_choices.to(z.device)
        k_idx = kc[torch.randint(0, len(kc), (B, T), device=z.device)]
        k = torch.tensor(HORIZONS, device=z.device)[k_idx]
        pos = torch.arange(T, device=z.device)[None].expand(B, T)
        tgt_pos = pos + k
        lengths = b["mask"].sum(1, keepdim=True)
        valid = b["mask"] & (tgt_pos < lengths)
        tgt_pos = tgt_pos.clamp(max=T - 1)
        target = torch.gather(zt, 1, tgt_pos[..., None].expand(B, T, D))
        if self.reg == "ema":
            target = target.detach()
        if self.mdn:
            mu, logvar, logit = self.pred(z, k_idx, b.get("act_cat"), b.get("act_players"))
            nll = mdn_nll(mu.float(), logvar.float(), logit.float(), target.float())[valid].mean()
            zhat = (logit.softmax(-1)[..., None] * mu).sum(-2)
            mse = ((zhat - target) ** 2).mean(-1)[valid].mean()
            pred_loss = nll
        else:
            zhat = self.pred(z, k_idx, b.get("act_cat"), b.get("act_players"))
            pred_loss = ((zhat.float() - target.float()) ** 2).mean(-1)[valid].mean()
        zv = z[b["mask"]]
        logs = {"pred": pred_loss.item()}
        if self.mdn:
            logs["mse_mean"] = mse.item()
        loss = pred_loss
        if self.reg == "vicreg":
            var, cov = vicreg_terms(zv.float())  # fp32 for numerics under fp16 autocast
            loss = loss + self.lam * (25 * var + cov)
            logs.update(var=var.item(), cov=cov.item())
        elif self.reg == "sigreg":
            sub = zv[torch.randperm(len(zv), device=zv.device)[:4096]].float()
            if self.sigreg_ref:  # LeJEPA: (1-lam)*pred + lam*EP(N-scaled), t in [-5,5]
                sr = sigreg(sub, t_max=5.0, symmetric=True)
                loss = (1 - self.lam) * pred_loss + self.lam * sr
            else:                # v1 (rounds 1-2): pred + 10*lam*mean EP
                sr = sigreg(sub)
                loss = loss + self.lam * sr / 4096 * 10
            logs.update(sigreg=sr.item())
        return loss, logs

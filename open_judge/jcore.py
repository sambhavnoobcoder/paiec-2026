"""Item judge core shared by the Kaggle judge run (G2) and the competition model.py, so both build the same prompts.

The prompt text, system description and item text are copied verbatim from x_j1/judge.py (the views every study used).
Runtime item view: features[:200], text[:400] (the Opus studies used the same cut); long view: 300 / 1500.
P(yes) is read from the next-token logits after the chat template (thinking off): softmax over the Yes vs No classes.
"""
import math

import torch

ITEM = ("You are an expert on AI models and AI benchmarks.\n\nAI system:\n{sysdesc}\n\n"
        "One item from a benchmark (graded by the benchmark's own rules):\n{item}\n\n"
        "Does this AI system answer this item correctly? Reply with Yes or No.")


def sysdesc(s):
    names = {"normalized_name": "name", "provider": "provider", "release_date": "release date", "harness": "harness",
             "reasoning_effort": "reasoning effort", "harness_version": "harness version",
             "subject_features_extra": "details"}
    out = []
    for k, lab in names.items():
        v = str(s.get(k) or "").strip()
        if v and v.lower() != "nan":
            out.append(f"- {lab}: {v[:400]}")
    return "\n".join(out) or "- (no details)"


def itemtxt(it):
    f = (it.get("features") or "").strip()
    return (f"[features: {f}]\n" if f else "") + (it.get("text") or "").strip()


def item_view(raw, long=False):
    """Competition item dict (item_features, item_content) -> the judge's view of it."""
    f, c = str(raw.get("item_features") or ""), str(raw.get("item_content") or "")
    return {"features": f[:300], "text": c[:1500]} if long else {"features": f[:200], "text": c[:400]}


class Judge:
    def __init__(self, tok, model, device="cuda"):
        self.tok, self.model, self.device = tok, model, device
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.yes = self._ids(["Yes", " Yes", "yes", " yes", "YES"])
        self.no = self._ids(["No", " No", "no", " no", "NO"])

    def _ids(self, words):
        ids = set()
        for w in words:
            e = self.tok.encode(w, add_special_tokens=False)
            if len(e) == 1:
                ids.add(e[0])
        return sorted(ids)

    def render(self, text):
        msgs = [{"role": "user", "content": text}]
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except Exception:  # noqa: BLE001 - templates that want typed content parts
            return self.tok.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}],
                                                add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def prompt(self, subject, view):
        return self.render(ITEM.format(sysdesc=sysdesc(subject), item=itemtxt(view)))

    @torch.no_grad()
    def p_yes(self, prompts, max_tokens=24000, max_bs=64, deadline=None):
        """[(p_yes, yes+no mass)] in input order; None where a prompt could not be scored (OOM at batch 1, deadline)."""
        import time
        enc = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
        out = [None] * len(prompts)
        i, cap = 0, max_bs
        while i < len(order):
            if deadline and time.time() > deadline:
                break
            L = len(enc[order[i]])
            n = max(1, min(cap, max_tokens // max(1, L), len(order) - i))
            idx = order[i:i + n]
            pad = self.tok.pad_token_id
            ids = torch.full((n, L), pad, dtype=torch.long)
            am = torch.zeros((n, L), dtype=torch.long)
            for r, j in enumerate(idx):
                e = enc[j]
                ids[r, L - len(e):] = torch.tensor(e)
                am[r, L - len(e):] = 1
            try:
                try:
                    lg = self.model(input_ids=ids.to(self.device), attention_mask=am.to(self.device), logits_to_keep=1).logits[:, -1, :].float()
                except TypeError:
                    lg = self.model(input_ids=ids.to(self.device), attention_mask=am.to(self.device)).logits[:, -1, :].float()
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if n == 1:
                    i += 1
                    continue
                cap = max(1, n // 2)
                continue
            lg = torch.nan_to_num(lg, nan=0.0, posinf=0.0, neginf=0.0)
            lp = torch.log_softmax(lg, -1)
            ly = torch.logsumexp(lp[:, self.yes], -1)
            ln = torch.logsumexp(lp[:, self.no], -1)
            for r, j in enumerate(idx):
                a, b = ly[r].item(), ln[r].item()
                m = max(a, b)
                out[j] = (math.exp(a - m) / (math.exp(a - m) + math.exp(b - m)), math.exp(a) + math.exp(b))
            i += n
        return out

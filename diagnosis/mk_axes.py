"""Save the text axes of chrono_v3_feats.py (normalized difference of normalized text features) to axes.npz for placebo_lo.py."""
import sys, numpy as np, torch, torch.nn.functional as F
from chrono_v3_feats import CATS, ENCODERS
from transformers import CLIPModel, CLIPProcessor
out = {}
for k, path in ENCODERS.items():
    m = CLIPModel.from_pretrained(path).eval(); p = CLIPProcessor.from_pretrained(path)
    with torch.no_grad():
        for c, (s, e) in CATS.items():
            t = F.normalize(m.get_text_features(**p(text=[s, e], return_tensors="pt", padding=True)).float(), dim=-1)
            out[f"{k}_{c}"] = F.normalize(t[1] - t[0], dim=-1).numpy()
np.savez("axes.npz", **out); print(len(out), "axes")

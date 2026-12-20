"""Vision-language readout with Qwen3-VL-8B-Instruct.
(a) per-frame state score: expected value of the digit 0-9 answer to "how far along is <process>" on each of
    the 6 stored frames -> VLM progress rho and range;
(b) first-vs-last progress score: expected value of 0-4 answer comparing frame 0 and frame 5 (same scale as
    the human study).
Usage: python vlm_readout.py GROUP [GROUP ...]; reads frames/<GROUP>/<pid>/{0..5}.jpg
"""
import os, sys, json, glob, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
ROOT = os.environ.get("CHRONO_ROOT", "."); OUT = f"{ROOT}/vlm"; os.makedirs(OUT, exist_ok=True)
MID = "Qwen/Qwen3-VL-8B-Instruct"
PROC = {
 "rusting": ("metal rusting", "shiny clean metal", "heavily rusted, corroded orange metal"),
 "ice_melting": ("ice melting", "a solid ice cube", "a puddle of water"),
 "melting": ("an object melting", "a solid frozen block", "a fully melted liquid puddle"),
 "fruit_rotting": ("fruit rotting", "fresh ripe fruit", "rotten, moldy, brown fruit"),
 "plant_dying": ("a plant dying", "a healthy green plant", "a dead, brown, wilted plant"),
 "candle_burning": ("a candle burning down", "a tall unburned candle", "a short, melted, burned-down candle stub"),
 "ripening": ("fruit ripening", "unripe green fruit", "ripe, colorful fruit"),
 "water_freezing": ("water freezing", "liquid water", "solid white ice"),
 "building_construction": ("a building being constructed", "an empty construction site", "a completed, finished building"),
}

def main(groups):
    model = Qwen3VLForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
    proc = AutoProcessor.from_pretrained(MID); proc.tokenizer.padding_side = "left"
    digit_ids = [proc.tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    assert all(i is not None and i >= 0 for i in digit_ids), digit_ids

    @torch.no_grad()
    def score(batch, ndig):
        """batch: list of (images, text). returns expected digit under the next-token distribution."""
        msgs = [[{"role": "user", "content": [*({"type": "image", "image": im} for im in ims), {"type": "text", "text": txt}]}] for ims, txt in batch]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        imgs = [im for ims, _ in batch for im in ims]
        inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
        logits = model(**inp).logits[:, -1, :].float()
        p = torch.softmax(logits[:, digit_ids[:ndig]], -1)
        return (p * torch.arange(ndig, device=p.device)).sum(-1).cpu().numpy().tolist(), p.max(-1).values.cpu().numpy().tolist()

    for g in groups:
        out = {}
        for d in sorted(glob.glob(f"{ROOT}/frames/{g}/*")):
            pid = os.path.basename(d); cat = next(c for c in sorted(PROC, key=len, reverse=True) if pid.startswith(c + "_"))
            name, s, e = PROC[cat]
            fr = [Image.open(f"{d}/{j}.jpg").convert("RGB") for j in range(6)]
            q_state = (f"This image is a frame from a time-lapse video of {name}. On a scale from 0 to 9, where 0 means "
                       f"{s} and 9 means {e}, how far along is the process in this image? Answer with a single digit.")
            q_prog = (f"These are the first and the last frame of a time-lapse video of {name} (from {s} to {e}). "
                      f"How much has the process advanced from the first frame to the last frame? Answer with a single digit: "
                      f"0 = no visible change, 1 = slight change, 2 = moderate change, 3 = large change, 4 = the process is complete.")
            st, conf = score([([im], q_state) for im in fr], 10)
            pg, pconf = score([([fr[0], fr[5]], q_prog), ([fr[0], fr[0]], q_prog), ([fr[5], fr[0]], q_prog)], 5)
            out[pid] = dict(cat=cat, state=st, state_conf=conf, prog=pg[0], prog_conf=pconf[0], prog_null_same=pg[1], prog_reversed=pg[2])
        assert out, f"no frames for {g}"
        json.dump(out, open(f"{OUT}/{g}.json", "w"))
        print(g, len(out), "clips; mean prog", round(float(np.mean([v["prog"] for v in out.values()])), 2), "same-frame null", round(float(np.mean([v["prog_null_same"] for v in out.values()])), 2), "reversed", round(float(np.mean([v["prog_reversed"] for v in out.values()])), 2), flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])

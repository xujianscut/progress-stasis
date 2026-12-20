# Diagnosing Under-Development of Irreversible Processes in Video Generation

Code, per-clip readouts and human annotations for the paper *Diagnosing Under-Development of Irreversible
Processes in Video Generation* (Jian Xu, Yanning Wu, Delu Zeng, John Paisley, Qibin Zhao).

Rusting, ripening, wilting or burning should move an attribute in one direction. A generated clip can fail by
moving it back, or by not moving it at all. Violation-based metrics see only the first failure. The
**progress-stasis protocol** measures both: the correlation of an attribute readout with time (progress) and the
fraction of clips without a detectable trend (stasis), next to reference footage of the same prompts. The repository
also contains the analysis of readout guidance, and repairs that are monotone by construction.

## Use the protocol on your own clips

`protocol.py` needs only NumPy and SciPy. Give it one row per clip and one column per frame, with any readout that
should increase along the process:

```bash
python protocol.py readouts.csv
python protocol.py diagnosis/feats/Wan22.npz --key a_b32 --every 2 --seed 1     # a group of the paper
```

```python
from protocol import clip_stats, summarize
s = clip_stats(a)      # a: (clips, frames); s["progress"], s["stasis"], s["trend_up"], s["trend_down"], s["range"]
```

`diagnosis/chrono_v3_feats.py` shows how the CLIP readouts of the paper are computed from video files.

## Installation

```bash
pip install -r requirements.txt
```

The analysis scripts run on a CPU from the data in this repository. Feature extraction, guidance and repair need a
GPU. Tested with Python 3.9, PyTorch 2.8, transformers 4.57 and diffusers 0.36. Run every script from inside its own
folder; figures are written to `figs/`.

## Diagnosis (`diagnosis/`)

Data: `feats/<GROUP>.npz` holds 16 per-frame readouts per clip for two CLIP encoders (`a_b32`, `a_l14`) with the
prompt, category and seed, for the reference footage (`REAL`), 16 generators of 2023-24, Wan2.2-A14B, Wan2.2-5B and
HunyuanVideo 1.5. `generic/`, `dd/` and `vlm/` hold the attribute-free, optical-flow and vision-language measurements.

| paper | command |
|---|---|
| Null behavior of the statistics (Sect. 4.1) | `python nulls.py`, `python power_check.py` |
| Temporal dependence (Sect. 4.2) | `python acf_check.py` |
| Placebo null (Sect. 4.2, Online Resource) | `python mk_tab_placebo.py`; from embeddings: `python mk_axes.py`, `python placebo_lo.py emb` |
| Vision-language readout (Sect. 4.3) | `python vlm_summary.py` |
| Generic monotonicity figure (Sect. 4.4) | `python mk_fig_generic.py` |
| Stasis and motion (Sect. 4.5) | `python dd_analysis.py` |
| Transition scores (Sect. 4.6) | `python placebo_lo.py emb` (summary in `placebo_lo.json`) |
| Main diagnosis table and figure (Sect. 5) | `python analyze_chrono.py`, then `python mk_tab_main.py`, `python mk_fig_diag.py` |
| Per-category table (Sect. 5.5) | `python mk_tab_cat.py` |
| 2025 models against the reference, negative prompt (Sect. 5.4) | `python wan_real_ci.py`, `python noneg_paired.py` |
| Example figures | `mk_fig_wan_ex.py`, `mk_fig_hv_ex.py` (need extracted frames in `wanex_frames/`) |

To recompute the readouts, download ChronoMagic-Bench and run the extractors inside `diagnosis/`
(`CHRONO_ROOT` selects another data folder):

```bash
bash download_chronomagic.sh
python chrono_v3_feats.py REAL OpenSora_12 CogVideoX-2B     # readouts and six frames per seed-1 clip
python chrono_emb.py REAL OpenSora_12                       # full CLIP embeddings for placebo_lo.py
python generic_frames.py REAL; python raft_dd.py REAL; python vlm_readout.py REAL
```

The 2025 models were sampled through the ComfyUI API with `mk_prompts.py`, `gen_wan22.py` and `gen_newmodels.py`.

## Human studies (`human/`)

`answers/` holds the anonymized ratings, `key_H1.json` and `key_H2.json` map items to clips and conditions.
H1 compares real and generated clips; H2 compares repaired filmstrips.

| paper | command |
|---|---|
| Human evaluation tables (Sect. 5.6, Sect. 7.4) | `python human_h1h2.py`, then `python mk_tab_human.py` |
| Questionnaires | `python mk_h1_html.py <frames_root> <out.html> SOURCE ...`, `python mk_h2_html.py <strip_dir> <out.html>` |

## Guidance (`guidance/`)

| paper | command |
|---|---|
| Post-hoc guidance and resampling on an injected reversal (Sect. 6.2) | `python posthoc_clip.py`, `python resample.py` |
| Five readouts (Sect. 6.2) | `python multi_readout.py` |
| In-loop guidance on Stable Diffusion v1.5 (Sect. 6.3) | `python guidance_sweep.py`, `python gsweep_ref.py`, then `python mk_fig_gsweep.py`, `python mk_fig_gsweep_ex.py` |
| Questionnaire of the guidance study (Sect. 6.3) | `python human_eval_page.py` |

## Repair (`repair/`)

| paper | command |
|---|---|
| Controlled renderer (Sect. 7.2) | `python controlled_repair.py`, `python monotone_arch.py` |
| Baselines and no-swap ablation table (Sect. 7.2) | `python baselines_ablation.py` |
| Multiple reversals (Sect. 7.2) | `python multiviol.py` |
| Supervision versus swap (Sect. 7.2) | `python ablation_sup.py` |
| Margin against repair quality (Sect. 7.2) | `python ablation_sweep.py`; figure from the log: `python mk_fig_ablation.py` |
| Monotone dynamics and progress floor (Sect. 7.3) | `python ms_dyn.py`, then `python mk_fig_dyn.py`; single runs: `monotone_dynamics.py`, `progress_floor.py` |
| Fit of the increment parameterizations (Online Resource) | `python dynbaselines.py` |
| Stable Diffusion content (Sect. 7.4) | `python sd_semisyn.py`, then `python mk_tab_sd.py`, `python mk_fig_sd_ex.py` |
| Natural clips (Sect. 8, Online Resource) | `python natural_repair.py OUTDIR`, then `python mk_tab_natrep.py` (needs the ChronoMagic-Bench archives) |
| Cost of autoencoding (Sect. 7.5) | `python quality_cost.py` |
| Readout breadth over sixteen processes (Sect. 4.3) | `python readout_breadth.py > results/readout_breadth.log`, then `python mk_fig_breadth.py` |

`results/` in `guidance/` and `repair/` holds the outputs behind the reported numbers. In the controlled renderer, training can end
with a decoder that ignores the attribute latent; the scripts print the faithfulness margin of every autoencoder, and the
paper reports those with a margin above 0.05.

## License

The code is released under the MIT license. Reference videos and the released generations belong to
[ChronoMagic-Bench](https://huggingface.co/datasets/BestWishYsh/ChronoMagic-Bench) and are not redistributed here.

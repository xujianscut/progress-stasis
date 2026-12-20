"""ChronoMagic prompts with Wan2.2-T2V-A14B (two experts, no LoRA) via the ComfyUI API: 832x480, 81 frames, 20 steps, cfg 3.5.
Usage: python gen_wan22.py --port 8188 --shard i/n --seeds 1,2 [--noneg]     (--noneg: empty negative prompt)"""
import json, time, urllib.request, argparse

NEG = ("色调艳丽,过曝,静态,细节模糊不清,字幕,风格,作品,画作,画面,静止,整体发灰,最差质量,低质量,JPEG压缩残留,"
       "丑陋的,残缺的,多余的手指,画得不好的手部,画得不好的脸部,畸形的,毁容的,形态畸形的肢体,手指融合,静止不动的画面,"
       "杂乱的背景,三条腿,背景人很多,倒着走")


def api_prompt(pos, seed, W, H, F, steps, prefix):
    half = steps // 2
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_high_noise_14B_fp16.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_low_noise_14B_fp16.safetensors", "weight_dtype": "default"}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 8.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp16.safetensors", "type": "wan", "device": "default"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": pos}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": NEG}},
        "11": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": W, "height": H, "length": F, "batch_size": 1}},
        "12": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["3", 0], "positive": ["9", 0], "negative": ["10", 0], "latent_image": ["11", 0],
                "add_noise": "enable", "noise_seed": seed, "steps": steps, "cfg": 3.5, "sampler_name": "euler", "scheduler": "simple",
                "start_at_step": 0, "end_at_step": half, "return_with_leftover_noise": "enable"}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "positive": ["9", 0], "negative": ["10", 0], "latent_image": ["12", 0],
                "add_noise": "disable", "noise_seed": seed, "steps": steps, "cfg": 3.5, "sampler_name": "euler", "scheduler": "simple",
                "start_at_step": half, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["8", 0]}},
        "15": {"class_type": "CreateVideo", "inputs": {"images": ["14", 0], "fps": 16.0}},
        "16": {"class_type": "SaveVideo", "inputs": {"video": ["15", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--prompts", default="prompts_wan.json")
    ap.add_argument("--manifest", default="manifest_wan.jsonl")
    ap.add_argument("--noneg", action="store_true")
    a = ap.parse_args()
    if a.noneg: globals()["NEG"] = ""
    items = json.load(open(a.prompts))
    jobs = [dict(id=it["id"], cat=it["cat"], seed=s, pos=it["pos"], state=it["state"],
                 prefix=f'video/chrono_wan{"_noneg" if a.noneg else ""}/{it["id"]}_s{s}') for s in map(int, a.seeds.split(",")) for it in items]
    i, n = map(int, a.shard.split("/"))
    jobs = jobs[i::n]
    print(len(jobs), "generations on port", a.port, flush=True)
    base = f"http://127.0.0.1:{a.port}"
    fo = open(a.manifest, "a")
    for j in jobs:
        r = post(base + "/prompt", {"prompt": api_prompt(j["pos"], j["seed"], 832, 480, 81, 20, j["prefix"])})
        pid = r["prompt_id"]; t0 = time.time()
        while True:
            time.sleep(5)
            h = json.loads(urllib.request.urlopen(base + f"/history/{pid}").read())
            if pid in h:
                st = h[pid].get("status", {}); outs = h[pid].get("outputs", {})
                files = [o.get("filename") for v in outs.values() for k in ("videos", "images", "gifs") for o in v.get(k, [])]
                j.update(prompt_id=pid, status=st.get("status_str"), files=files, secs=round(time.time() - t0, 1))
                fo.write(json.dumps(j) + "\n"); fo.flush()
                print(j["prefix"], st.get("status_str"), files, f'{j["secs"]}s', flush=True)
                break
            if time.time() - t0 > 1800:
                print("TIMEOUT", j["prefix"], flush=True); break
    print("done", len(jobs), flush=True)


if __name__ == "__main__":
    main()

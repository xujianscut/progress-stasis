"""ChronoMagic prompts with two further recent generators via ComfyUI API.
  hv15  : HunyuanVideo 1.5 T2V 480p (8.3B), 848x480, 121 frames @24 fps, 30 steps, cfg 6, shift 5, euler/simple, empty negative prompt
  wan5b : Wan2.2-TI2V-5B (dense 5B, Wan2.2 VAE), 1280x704, 121 frames @24 fps, 20 steps, cfg 5, shift 8, uni_pc/simple, Wan default negative prompt
Usage: python gen_newmodels.py --model hv15 --port 8500 --shard i/n --seeds 1 --prompts prompts_wan.json --manifest m.jsonl
"""
import json, time, urllib.request, argparse
WAN_NEG = ("色调艳丽,过曝,静态,细节模糊不清,字幕,风格,作品,画作,画面,静止,整体发灰,最差质量,低质量,JPEG压缩残留,"
           "丑陋的,残缺的,多余的手指,画得不好的手部,画得不好的脸部,畸形的,毁容的,形态畸形的肢体,手指融合,静止不动的画面,"
           "杂乱的背景,三条腿,背景人很多,倒着走")
def graph(model, pos, seed, prefix):
    if model == "hv15":
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "hunyuanvideo1.5_480p_t2v_fp16.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
            "3": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
                  "clip_name2": "byt5_small_glyphxl_fp16.safetensors", "type": "hunyuan_video_15", "device": "default"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "hunyuanvideo15_vae_fp16.safetensors"}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": pos}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": ""}},
            "7": {"class_type": "EmptyHunyuanVideo15Latent", "inputs": {"width": 848, "height": 480, "length": 121, "batch_size": 1}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
                  "seed": seed, "steps": 30, "cfg": 6.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
            "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 24.0}},
            "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}}
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp16.safetensors", "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": pos}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": WAN_NEG}},
        "7": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["4", 0], "width": 1280, "height": 704, "length": 121, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0],
              "seed": seed, "steps": 20, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 24.0}},
        "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}}
def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["hv15", "wan5b"]); ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--seeds", default="1")
    ap.add_argument("--prompts", default="prompts_wan.json"); ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); items = json.load(open(a.prompts)); assert items
    jobs = [dict(id=it["id"], cat=it["cat"], seed=s, pos=it["pos"], prefix=f'video/chrono_{a.model}/{it["id"]}_s{s}')
            for s in map(int, a.seeds.split(",")) for it in items]
    i, n = map(int, a.shard.split("/")); jobs = jobs[i::n]
    if a.limit: jobs = jobs[:a.limit]
    print(len(jobs), a.model, "generations on port", a.port, flush=True)
    base = f"http://127.0.0.1:{a.port}"; fo = open(a.manifest, "a")
    for j in jobs:
        r = post(base + "/prompt", {"prompt": graph(a.model, j["pos"], j["seed"], j["prefix"])}); pid = r["prompt_id"]; t0 = time.time()
        while True:
            time.sleep(5)
            h = json.loads(urllib.request.urlopen(base + f"/history/{pid}").read())
            if pid in h:
                st = h[pid].get("status", {}); outs = h[pid].get("outputs", {})
                files = [o.get("filename") for v in outs.values() for k in ("videos", "images", "gifs") for o in v.get(k, [])]
                j.update(prompt_id=pid, status=st.get("status_str"), files=files, secs=round(time.time() - t0, 1))
                fo.write(json.dumps(j, ensure_ascii=False) + "\n"); fo.flush()
                print(j["prefix"], st.get("status_str"), files, f'{j["secs"]}s', flush=True); break
            if time.time() - t0 > 2400: print("TIMEOUT", j["prefix"], flush=True); break
    print("done", len(jobs), flush=True)
if __name__ == "__main__": main()

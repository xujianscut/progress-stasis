"""Prompts of the nine monotone-attribute categories of ChronoMagic-Bench -> prompts_wan.json (used for the 2025 models)."""
import csv, json, re, collections
C = ["rusting","ice_melting","melting","fruit_rotting","plant_dying","candle_burning","ripening","water_freezing","building_construction"]
rows = list(csv.DictReader(open("Captions/ChronoMagic-Bench.csv")))
out = []
for x in rows:
    m = re.match(r"(.+)_(\d+)(\.\d+)?$", x["videoid"])
    if m and m.group(1) in C:
        out.append(dict(id="%s_%02d%s" % (m.group(1), int(m.group(2)), m.group(3) or ""), cat=m.group(1), pos=x["name"], state=""))
out.sort(key=lambda d: d["id"])
json.dump(out, open("prompts_wan.json", "w"), indent=1)
print(len(out), collections.Counter(d["cat"] for d in out))

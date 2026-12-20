# Download the ChronoMagic-Bench captions, reference videos and released generations (run inside diagnosis/).
mkdir -p Captions Results/Open_Source Videos
B=https://huggingface.co/datasets/BestWishYsh/ChronoMagic-Bench/resolve/main
for f in Captions/ChronoMagic-Bench-150.csv Captions/ChronoMagic-Bench.csv Results/Open_Source/OpenSoraPlan-V12.zip Results/Open_Source/ModelScopeT2V.zip Results/Open_Source/MCM-MSLAION.zip Results/Open_Source/ZeroScope.zip Results/Open_Source/MagicTime.zip Results/Open_Source/OpenSora_12.zip Results/Open_Source/CogVideoX-2B.zip Videos/Reference_Videos.zip Results/Open_Source/Animatediff-V3.zip Results/Open_Source/Text2Video-Zero.zip Results/Open_Source/OpenSora_11.zip Results/Open_Source/EasyAnimateV3.zip Results/Open_Source/VideoCrafter2.zip Results/Open_Source/LaVie.zip Results/Open_Source/Latte.zip Results/Open_Source/OpenSoraPlan-V11.zip Results/Open_Source/OpenSoraPlan-V11-TimeLapse.zip; do
  [ -s "$f" ] && continue
  curl -sL --retry 5 -o "$f.part" "$B/$f" && mv "$f.part" "$f" && echo "done $f $(date +%T)"
done
echo ALLDONE

#!/bin/bash
# yt_fetch.sh: 4K60 no-commentary gameplay from YouTube, whole video, video-only single VP9 stream (native download,
# no ffmpeg: the static one segfaults on DNS on idi). 5-25 min videos, 2 per game. Downscale to 1080p at read time.
# titles mentioning frame generation / DLSS 3+ / FSR 3+ / AFMF are skipped: those frames are already AI-interpolated
cd ~/framegen/data/yt
for game in "cyberpunk 2077" "forza horizon 5" "call of duty modern warfare 3" "red dead redemption 2" "elden ring" "god of war ragnarok"; do
  dir=${game// /-}; mkdir -p "$dir"
  ~/framegen/venv/bin/yt-dlp --flat-playlist --print "%(id)s|%(duration)s|%(title)s" "ytsearch15:$game 4k 60fps no commentary gameplay" 2>/dev/null \
    | grep -viE "frame ?gen|dlss ?[345]|fsr ?[34]|afmf|lossless scaling|trailer|montage|edit|comparison|vs" \
    | awk -F'|' '$2 >= 300 && $2 <= 1500' | head -2 | cut -d'|' -f1 \
    | while read id; do
        ~/framegen/venv/bin/yt-dlp -q --no-warnings --no-part \
          -f "bv*[height>=2160][fps>=50][vcodec^=vp][protocol=https]/bv*[height>=1440][fps>=50][vcodec^=vp][protocol=https]" \
          -o "$dir/%(id)s.%(ext)s" --print-to-file "%(id)s|%(height)s|%(fps)s|%(duration)s|%(title)s" titles.txt \
          "https://www.youtube.com/watch?v=$id" 2>&1 || echo "FAIL $dir $id"
      done
done
echo FETCH_DONE

#!/bin/bash
# yt_fetch_train.sh: TRAINING gameplay, games disjoint from every test game (cyberpunk/forza/elden/cod/minecraft/valorant).
# 1 video per game, 5-12 min, 4K60 (else 1440p60) VP9 video-only, native download, 4 games in parallel.
cd ~/framegen/data && mkdir -p yt_train && cd yt_train
fetch() {
  game="$1"; dir=${game// /-}; mkdir -p "$dir"
  ~/framegen/venv/bin/yt-dlp --flat-playlist --print "%(id)s|%(duration)s|%(title)s" "ytsearch15:$game 4k 60fps no commentary gameplay" 2>/dev/null \
    | grep -viE "frame ?gen|dlss ?[345]|fsr ?[34]|afmf|lossless scaling|trailer|montage|edit|comparison|vs" \
    | awk -F'|' '$2 >= 300 && $2 <= 720' | head -1 | cut -d'|' -f1 \
    | while read id; do
        ~/framegen/venv/bin/yt-dlp -q --no-warnings --no-part \
          -f "bv*[height>=2160][fps>=50][vcodec^=vp][protocol=https]/bv*[height>=1440][fps>=50][vcodec^=vp][protocol=https]" \
          -o "$dir/%(id)s.%(ext)s" --print-to-file "$dir|%(id)s|%(height)s|%(fps)s|%(duration)s|%(title)s" titles.txt \
          "https://www.youtube.com/watch?v=$id" 2>&1 || echo "FAIL $dir $id"
      done
}
export -f fetch
printf '%s\n' "horizon forbidden west" "spider-man 2" "alan wake 2" "hogwarts legacy" "ghost of tsushima" \
  "the last of us part 1" "assassins creed mirage" "battlefield 2042" "black myth wukong" "star wars jedi survivor" \
  "doom eternal" "resident evil 4 remake" | xargs -P 4 -I{} bash -c 'fetch "{}"'
echo FETCH_DONE

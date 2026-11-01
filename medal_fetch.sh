cd ~/framegen/data/aaa
for f in urls_*.txt; do g=${f#urls_}; g=${g%.txt}; mkdir -p $g
  ~/framegen/venv/bin/yt-dlp --no-warnings --no-progress -f "best[height=1080][fps=60]" --sleep-interval 3 --download-archive $g/done.txt -o "$g/%(id)s.%(ext)s" -a $f
done
echo FETCH_DONE

#!/bin/bash
# Double-click to start the app (Mac). Uses the "wegot" Python setup if it exists.
cd "$(dirname "$0")"
for base in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/anaconda3" "/opt/miniconda3" "/opt/homebrew/anaconda3"; do
  [ -f "$base/etc/profile.d/conda.sh" ] && source "$base/etc/profile.d/conda.sh" && break
done
conda activate wegot 2>/dev/null || echo "(Using your default Python)"
python -m streamlit run app.py

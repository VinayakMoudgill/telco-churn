#!/usr/bin/env bash
# Telco Churn app launcher: sets up the environment, trains the model if needed,
# starts the Streamlit app and prints the local link.
#
# Usage:  ./run.sh            start the app (trains only if no model is saved)
#         ./run.sh --retrain  retrain the model first
#         PORT=8600 ./run.sh  use a specific port
set -e

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

# 1. Virtual environment + dependencies (first run only)
if [ ! -x .venv/bin/python ]; then
  echo "Setting up virtual environment (first run only)..."
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
fi

# 2. Train the model if it's missing or --retrain was given
if [ "$1" = "--retrain" ] || [ ! -f models/churn_model.joblib ]; then
  [ "$1" = "--retrain" ] && shift
  echo "Training model..."
  .venv/bin/python train.py
fi

# 3. Pick a free port (8501 by default, next free one if taken)
PORT="${PORT:-8501}"
while (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  PORT=$((PORT + 1))
done

URL="http://localhost:$PORT"
echo
echo "========================================"
echo "  Telco Churn app running at:"
echo "  $URL"
echo "  (Ctrl+C to stop)"
echo "========================================"
echo

# 4. Start the app
exec .venv/bin/python -m streamlit run app.py \
  --server.port "$PORT" \
  --server.headless true \
  --browser.gatherUsageStats false \
  "$@"

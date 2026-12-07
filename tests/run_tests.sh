#!/bin/bash
# Run dataset tests using Hydra paths config
# Usage: ./tests/run_tests.sh [paths-config] [pytest-options]
# Examples:
#   ./tests/run_tests.sh mycluster -v
#   ./tests/run_tests.sh mycluster -v -k "TestReadDataReturnFormat"

# =============================================================================
# Configuration
# =============================================================================
# Default paths config under channel_mixer/conf/paths: $PATHS_CONFIG, else the example
DEFAULT_PATHS_CONFIG="${PATHS_CONFIG:-example}"

# A first argument that is not a pytest option names the paths config
if [[ -n "$1" && "$1" != -* ]]; then
    PATHS_CONFIG="$1"
    shift
else
    PATHS_CONFIG="$DEFAULT_PATHS_CONFIG"
fi

# =============================================================================
# Run tests
# =============================================================================
echo "Using paths config: $PATHS_CONFIG"
# Without the data every dataset test is skipped, so a wrong path must fail here
DATA_PATH=$(python -c "from tests.conftest import _load_paths_config; print(_load_paths_config('$PATHS_CONFIG')['base_data_path'])") || exit 1
if [[ ! -d "$DATA_PATH" ]]; then
    echo "ERROR: base_data_path '$DATA_PATH' of paths config '$PATHS_CONFIG' does not exist." >&2
    echo "Pass your paths config: ./tests/run_tests.sh <name> (channel_mixer/conf/paths/<name>.yaml)" >&2
    exit 1
fi
pytest tests/test_datasets.py --paths-config "$PATHS_CONFIG" "$@"

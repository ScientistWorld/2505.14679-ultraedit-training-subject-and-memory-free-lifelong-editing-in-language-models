#!/bin/bash
# Review probe: reference UltraEdit with normalization statistics frozen after turn 1 plus the
# knowledge-preservation term at lambda 300 (the claimed better variant's setting).
set -euo pipefail
cd /home/user
source editors/ultraedit/config.env
exec python3 -m method.editor_main "$1" --editor ultraedit --modules qwen2.5-paper --eta "$ETA" --norm frozen --preserve-lambda 300

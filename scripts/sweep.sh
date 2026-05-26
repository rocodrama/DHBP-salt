#!/usr/bin/env bash
# W&B Bayesian 하이퍼파라미터 탐색 (lr / encoder / loss weight)
# 먼저 wandb login 이 되어 있어야 합니다.

# sweep 등록 → sweep ID 출력
wandb sweep sweep.yaml

# 출력된 <sweep_id> 를 아래에 붙여넣고 실행하세요.
# wandb agent <entity>/<project>/<sweep_id>

"""Resume Case 4 GPU from 1.9M to 2M with a separate log directory."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'case4/logs/horizon_no_apply_40_20_20_20_step10_2000k_gpu/1215_104754'
CHECKPOINT = SOURCE / 'agent-1900000'
OUTPUT = SOURCE.parent.with_name(SOURCE.parent.name + '_resume1900k')


def main():
    import torch
    config = json.loads((SOURCE / 'config.json').read_text())
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    assert saved['episode'] == 1900000 and config['episodes'] == 2000000
    assert not saved['actions-applied'] and not config['apply_actions']
    assert config['critic_update_interval_steps'] == 10
    assert config['horizon_stages'][-1] == dict(end_episode=2000000, end_time_s=390)
    if (SOURCE / 'agent-2000000').exists() or any(OUTPUT.glob('*/agent-2000000')):
        sys.exit('Final checkpoint already exists')
    print('Checkpoint verified:', CHECKPOINT)
    if not torch.cuda.is_available():
        sys.exit('CUDA unavailable. Training has not started.')
    sys.path.insert(0, str(ROOT))
    import case1.train_terminal_return
    from main_training_TD3_async import TD3, train_async
    assert TD3.device.type == 'cuda'
    probe = torch.zeros(1, device=TD3.device)
    torch.cuda.synchronize(probe.device)
    config.update(resume_checkpoint=str(CHECKPOINT), log_dir=str(OUTPUT),
                  entrypoint='case4/resume_gpu_1900k.py',
                  run_command=[sys.executable,'-u','-B',str(Path(__file__).resolve())],
                  learner_device=str(probe.device), gpu_name=torch.cuda.get_device_name(probe.device),
                  torch_version=torch.__version__, torch_cuda_version=torch.version.cuda)
    print('Completed:', train_async(config)[0])


if __name__ == '__main__':
    main()

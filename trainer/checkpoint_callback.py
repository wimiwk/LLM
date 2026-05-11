import os
import shutil
from transformers import TrainerCallback


class KeepSelectedCheckpointsCallback(TrainerCallback):
    def __init__(self, output_dir, keep_steps):
        self.output_dir = output_dir
        self.keep_steps = set(int(step) for step in keep_steps)

    def on_save(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if step in self.keep_steps:
            return control

        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{step}")
        if os.path.exists(checkpoint_dir):
            shutil.rmtree(checkpoint_dir)

        return control

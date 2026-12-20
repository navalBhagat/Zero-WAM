# NoiseICL on Zero-WAM

Transfer human-demonstration information into the initial video noise of a frozen
Zero-WAM. [Installation](INSTALL.md) · [Upstream model/training](old_readme.md) ·
[Campaigns](experiments/README.md) · [Method](experiments/docs/noise_inversion.md)

At each robot chunk, the oracle generates an ICL video prediction using the human
demo and current robot history. It removes the human context, rebuilds that same
robot history, reverses the predicted video into noise, and generates actions
without ICL or language. Only the final actions advance the simulator.

The learned adapter replaces this teacher/reversal operation with a residual
ViT/MLP, a flow DiT, or a pretrained LoRA refiner. It receives Gaussian noise, human video latents, robot history
and prior actions; the Zero-WAM backbone still receives no human context or text.

The ICL teacher uses the demo's cached caption and an empty target instruction.
Inversion, control and learned sampling use neither text nor human KV context.
Keep caption-free historical runs separate from caption-restored results.

See [training](experiments/docs/training.md) for audits and overfit checks, and
[flow DiT](experiments/docs/noise_dit.md) for five-step noise correction.

Run `python experiments/scripts/noiseicl.py --help`. Planning never submits jobs;
submission is an explicit, bounded command. Start with one full task before
scaling. GPU execution and task success must be checked on the target cluster.

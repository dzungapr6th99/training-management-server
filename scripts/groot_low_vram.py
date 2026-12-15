"""Train GR00T's action block (projector + Action DiT, VLM frozen) on a 16 GB GPU: groot_launch_wrapper.py --studio-low-vram.

Weights, gradients and AdamW's first moment sit on the GPU in bf16. What bf16 drops from each weight (kept as a second bf16 number, about
16 bits together) and the second moment (float32) stay in RAM; each tensor is moved to the GPU only while it is updated. Of the per-robot layers (32 robots) only the rows that get a gradient, i.e. this robot's, are updated.
The optimizer is not written to the checkpoints, so a run cannot be resumed; start a new one from its last checkpoint instead.
"""
import torch


class PinnedRam:
    """Zeroed tensors cut from 1 GB blocks: pin_memory() on each tensor would round its size up to a power of two."""

    BLOCK = 2**30

    def __init__(self):
        self.block, self.used = None, self.BLOCK

    def zeros(self, like, dtype):
        size = like.numel() * dtype.itemsize
        if size > self.BLOCK:
            return torch.zeros(like.shape, dtype=dtype).pin_memory()
        if self.used + size > self.BLOCK:
            self.block, self.used = torch.zeros(self.BLOCK, dtype=torch.uint8, pin_memory=True), 0
        part = self.block[self.used:self.used + size]
        self.used += (size + 63) // 64 * 64
        return part.view(dtype).view(like.shape)


class RamAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, rows=None):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        self.rows = rows or {}  # parameter -> index of the only row that is trained
        self.t = 0
        self.ram = PinnedRam()

    def _view(self, p, x):
        return x[self.rows[p]] if p in self.rows else x

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure else None
        self.t += 1
        for group in self.param_groups:
            b1, b2 = group["betas"]
            c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
            for p in group["params"]:
                if p.grad is None:
                    continue
                w16, g = self._view(p, p.data), self._view(p, p.grad).float()
                s = self.state[p]
                if not s:
                    s["r"] = self.ram.zeros(w16, w16.dtype)  # exact weight - its bf16 value
                    s["v"] = self.ram.zeros(w16, torch.float32)
                    s["m"] = torch.zeros_like(w16)  # bf16, on the GPU
                r, v = s["r"].to(p.device, non_blocking=True), s["v"].to(p.device, non_blocking=True)
                w = w16.float().add_(r)
                m = s["m"].float().mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                if group["weight_decay"]:
                    w.mul_(1 - group["lr"] * group["weight_decay"])
                w.addcdiv_(m, (v / c2).sqrt_().add_(group["eps"]), value=-group["lr"] / c1)
                w16.copy_(w)
                s["m"].copy_(m)
                s["r"].copy_(r.copy_(w.sub_(w16)), non_blocking=True)
                s["v"].copy_(v, non_blocking=True)
        torch.cuda.synchronize()
        return loss


def install():
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

    # past this the driver silently moves GPU memory to RAM; below it PyTorch frees its own cache first
    torch.cuda.set_per_process_memory_fraction(0.9)
    create_model, prepare_input = Gr00tN1d7Pipeline._create_model, Gr00tN1d7.prepare_input

    def create_bf16(pipeline):
        if pipeline.config.model.tune_llm or pipeline.config.model.tune_visual:
            raise SystemExit("--studio-low-vram trains the action block only: freeze Visual and Reason")
        model = create_model(pipeline).to(torch.bfloat16)
        torch.cuda.empty_cache()
        save = model.save_pretrained
        # small files: each one is copied to RAM as a whole while it is written
        model.save_pretrained = lambda *a, **k: (torch.cuda.empty_cache(), save(*a, **{**k, "max_shard_size": "1GB"}))[1]
        return model

    def prepare_fp32(self, inputs):  # the targets and the noise stay exact; only the layers compute in bf16
        exact = {k: inputs[k] for k in ("state", "action") if k in inputs}
        backbone, action = prepare_input(self, inputs)
        for k, x in exact.items():
            action[k] = x.to(self.device, dtype=torch.float32)
        return backbone, action

    def create_optimizer(self):
        if self.optimizer is None:
            decay = set(self.get_decay_parameter_names(self.model))
            named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
            n_robots = self.model.config.max_num_embodiments
            robot = self.train_dataset.processor.embodiment_id_mapping["new_embodiment"]
            rows = {p: robot for n, p in named
                    if any(k in n for k in ("state_encoder.", "action_encoder.", "action_decoder.")) and p.shape[0] == n_robots}
            a = self.args
            self.optimizer = RamAdamW(
                [{"params": [p for n, p in named if n in decay], "weight_decay": a.weight_decay},
                 {"params": [p for n, p in named if n not in decay], "weight_decay": 0.0}],
                lr=a.learning_rate, betas=(a.adam_beta1, a.adam_beta2), eps=a.adam_epsilon, rows=rows)
            total = sum((p[rows[p]] if p in rows else p).numel() for _, p in named)
            print(f"[studio] 16 GB: train {total / 1e6:.0f} M tham số của khối action, {len(rows)} lớp chỉ train phần robot số {robot}, "
                  f"optimizer để ở RAM (~{total * 6 / 2**30:.0f} GB)", flush=True)
        return self.optimizer

    Gr00tN1d7Pipeline._create_model = create_bf16
    Gr00tN1d7.prepare_input = prepare_fp32
    Gr00tTrainer.create_optimizer = create_optimizer

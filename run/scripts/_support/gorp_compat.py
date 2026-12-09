"""Apply three checkpoint/evaluation fixes to GORP in memory, then run it.

The pinned upstream file remains unchanged. Exact source anchors make this fail
closed if a future checkout differs from the version audited here.
"""

from pathlib import Path
import sys


PATCHES = (
    (
        "        model = PeftModel.from_pretrained(model, model_args.model_name_or_path)\n",
        """        model = PeftModel.from_pretrained(model, model_args.model_name_or_path)
        full_rank_path = os.path.join(model_args.model_name_or_path, "full_rank.pt")
        if not os.path.isfile(full_rank_path):
            raise FileNotFoundError(f"GORP full-rank checkpoint missing: {full_rank_path}")
        full_rank = torch.load(full_rank_path, map_location="cpu")
        named = dict(model.named_parameters())
        if not full_rank or any(name not in named for name in full_rank):
            raise ValueError("GORP full-rank checkpoint does not match the loaded model")
        with torch.no_grad():
            for name, value in full_rank.items():
                named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
""",
    ),
    (
        "        train_result = trainer.train(resume_from_checkpoint=checkpoint, modelpath=peft_model_id)\n",
        """        prior_basis_path = (model_args.model_name_or_path
                            if "adapter" in model_args.model_name_or_path else peft_model_id)
        train_result = trainer.train(resume_from_checkpoint=checkpoint, modelpath=prior_basis_path)
""",
    ),
    (
        "        trainer.model.save_pretrained(peft_model_id, safe_serialization=False)\n",
        """        trainer.model.save_pretrained(peft_model_id, safe_serialization=False)
        full_rank = {name: param.detach().cpu()
                     for name, param in trainer.model.named_parameters()
                     if re.fullmatch(training_args.optim_target_modules, name)
                     and name.endswith(".weight")
                     and "lora_" not in name and "loranew_" not in name}
        if not full_rank:
            raise ValueError("GORP selected no full-rank parameters for checkpointing")
        torch.save(full_rank, os.path.join(peft_model_id, "full_rank.pt"))
""",
    ),
    (
        "    if local_rank == 0:\n        grad_mat = trainer.get_grad_matrix_from_grad()\n",
        "    if training_args.do_train and local_rank == 0:\n        grad_mat = trainer.get_grad_matrix_from_grad()\n",
    ),
)


def patched_source(path):
    source = Path(path).read_text()
    for before, after in PATCHES:
        if source.count(before) != 1:
            raise ValueError(f"GORP source anchor missing or duplicated: {before[:70]!r}")
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    return source


def main():
    program = Path(sys.argv[1]).resolve()
    source = patched_source(program)
    sys.path.insert(0, str(program.parent))
    sys.argv = [str(program), *sys.argv[2:]]
    scope = {"__name__": "__main__", "__file__": str(program), "__package__": None}
    exec(compile(source, str(program), "exec"), scope)


if __name__ == "__main__":
    main()

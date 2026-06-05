"""Pretrain on FineWeb-Edu .bin — stage 5. Run from project root."""
# TODO: mmap dataloader, AdamW, warmup+cosine, grad_accum, ckpt/resume
#
# Logging (see src/train_log.py):
#   logger = TrainLogger(wandb_config=asdict(cfg))
#   timer = StepTimer()
#   logger.log_step(step=step, train_loss=loss, lr=scheduler.get_last_lr()[0],
#                   step_time_s=timer.lap(), batch_tokens=micro_batch * seq_len * grad_accum,
#                   val_loss=val_loss)  # val_loss every 250 steps


def main() -> None:
    raise NotImplementedError("train_pretrain — see doc/nanoGPT-124M-详细实现计划.md §阶段 5")


if __name__ == "__main__":
    main()

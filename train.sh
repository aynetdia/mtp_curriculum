#!/bin/bash

conda activate mtp

torchrun \
--nproc_per_node=4 \
--master_port=29501 \
train.py \
--model_size "1.3b" \
--n_future_tokens 4 \
--head_type "TL" \
--token_type "subword" \
--n_future_tokens 4 \
--curriculum \
--curriculum_type "forward" \
--data_path "./" \
--output_dir "./output_dir" \
--num_train_epochs 1 \
--per_device_train_batch_size 8 \
--gradient_accumulation_steps 32 \
--eval_strategy "no" \
--save_strategy "no" \
--optim "adamw_torch" \
--learning_rate 2e-4 \
--weight_decay 0.1 \
--adam_beta2 0.95 \
--warmup_ratio 0.1 \
--lr_scheduler_type "cosine_with_min_lr" \
--lr_scheduler_kwargs '{"min_lr_rate": 0.1}' \
--logging_steps 1 \
--fsdp "full_shard auto_wrap" \
--fsdp_transformer_layer_cls_to_wrap "LlamaDecoderLayer" \
--report_to "wandb" \
--run_name "run_name" \
--bf16 True \
--tf32 True
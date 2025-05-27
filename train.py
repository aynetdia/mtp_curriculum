import torch
import math
from dataclasses import dataclass, field

from model.model_config import MTPLlamaConfig
from model.model import FullMTPLlamaForCausalLM, LinMTPLlamaForCausalLM
from model.trainer import MTPTrainer
from model.byte_tokenizer import ByteTokenizer

from datasets import load_from_disk
from transformers import TrainingArguments, HfArgumentParser, DataCollatorForLanguageModeling, AutoTokenizer, set_seed

@dataclass
class ModelArguments:
    model_size: str = field(default = "1.3b")
    n_future_tokens: int = field(default = 1)
    head_type: int = field(default = "TL")
    token_type: str = field(default = "subword")
    curriculum: bool = field(default = False)
    curriculum_type: str = field(default = "forward")
    data_path: str = field(default = "./")

def train():
    parser = HfArgumentParser((ModelArguments, TrainingArguments))
    model_args, training_args = parser.parse_args_into_dataclasses()

    if model_args.token_type == "subword":
        tokenizer = AutoTokenizer.from_pretrained("tokenizer_path")
        vocab_size = math.ceil(tokenizer.vocab_size / 64) * 64
    elif model_args.token_type == "byte":
        tokenizer = ByteTokenizer()
        vocab_size = 320
    data = load_from_disk(model_args.data_path + "preprocessed_data_path")

    if model_args.model_size == "1.3b":
        config = MTPLlamaConfig(
            hidden_size=2048,
            num_hidden_layers=24,
            num_attention_heads=32,
            max_position_embeddings=2048,
            vocab_size=vocab_size,
            intermediate_size=5632,
            n_future_tokens=model_args.n_future_tokens, 
            curriculum=model_args.curriculum, 
            curriculum_type=model_args.curriculum_type,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16
            )
    elif model_args.model_size == "3b":
        config = MTPLlamaConfig(
                hidden_size=3072,
                num_hidden_layers=28,
                num_attention_heads=24,
                max_position_embeddings=2048,
                vocab_size=vocab_size,
                intermediate_size=8192,
                n_future_tokens=model_args.n_future_tokens, 
                curriculum=model_args.curriculum, 
                curriculum_type=model_args.curriculum_type,
                attn_implementation="flash_attention_2",
                torch_dtype=torch.bfloat16
                )
        
    model_class = LinMTPLlamaForCausalLM if model_args.head_type == "LL" else FullMTPLlamaForCausalLM

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Use the custom model and trainer
    set_seed(42)
    model = model_class(config=config)
    trainer = MTPTrainer(
        model=model,
        args=training_args,
        train_dataset=data,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(output_dir=training_args.output_dir)
    # torch.save(trainer.model.state_dict(), os.path.join(training_args.output_dir, "pytorch_model.bin"))

if __name__ == "__main__":
    train()
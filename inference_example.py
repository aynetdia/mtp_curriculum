import torch

from model.byte_tokenizer import ByteTokenizer

from model.model_config import MTPLlamaConfig
from model.model import FullMTPLlamaForCausalLM

def predict_next_speculative(model, input_ids):
    """
    Predict the next tokens for all heads in parallel.
    """
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=True)

        logits = torch.stack(outputs.logits, dim=1) # shape: (batch_size, n_heads, seq_len, vocab_size)
        
        # get the most likely tokens for each head
        predicted_tokens = torch.argmax(logits[:, :, -1, :], dim=-1)  # shape: (batch_size, n_heads)
    
    return predicted_tokens

def blockwise_parallel_decode(model, input_tokens, block_size, max_len, eos_token_id):
    """
    Perform blockwise parallel decoding using multiple LM heads on a batch of inputs.

    Returns:
        torch.Tensor: A tensor of decoded token IDs for each item in the batch.
    """
    
    decoded_tokens = input_tokens.clone()  # initialize with input tokens
    batch_size = input_tokens.size(0)
    eos_generated = torch.zeros(batch_size, dtype=torch.bool, device=input_tokens.device)  # tracks eos

    while (decoded_tokens.size(1) - input_tokens.size(1)) < max_len:
        # make the first prediction
        # 1st - always correct; 2nd - speculative
        new_tokens = predict_next_speculative(model, decoded_tokens)  # shape: (batch_size, block_size)

        do_pred, break_after_eos_check = True, False
        for i in range(1, block_size):
            if do_pred:
                # temp sequence includes all tokens up to the current token
                decoded_tokens = torch.cat((decoded_tokens, new_tokens[:, :i]), dim=1)
                verify_preds = predict_next_speculative(model, decoded_tokens)

            # verify speculative tokens
            verification_mask = (verify_preds[:, i-1] == new_tokens[:, i])  # shape: (batch_size, block_size)
            if torch.all(verification_mask):
                decoded_tokens = torch.cat((decoded_tokens, new_tokens[:, i].unsqueeze(1)), dim=1)
                do_pred, break_after_eos_check = False, False
            else:
                # replace incorrect tokens (where verification_mask is False) with main head predictions
                decoded_tokens = torch.cat((decoded_tokens, verify_preds[:, i-1].unsqueeze(1)), dim=1)
                break_after_eos_check = True

            # check for EOS
            eos_generated |= (decoded_tokens[:, -1] == eos_token_id)
            # replace subsequent tokens with EOS in seqs where EOS is generated
            if eos_generated.any():
                eos_fill = eos_token_id * torch.ones((batch_size, 1), dtype=model.dtype, device=input_tokens.device)
                decoded_tokens[:, -1] = torch.where(
                    eos_generated.unsqueeze(1),  # if eos was generated
                    eos_fill,                    # replace with EOS
                    decoded_tokens[:, -1],      # otherwise, keep the last token
                )
            if torch.all(decoded_tokens[:, -1] == eos_token_id):
                return decoded_tokens
            elif break_after_eos_check:
                break
            elif (decoded_tokens.size(1) - input_tokens.size(1)) >= max_len:
                break

    return decoded_tokens

def main():
    tokenizer = ByteTokenizer()
    config = MTPLlamaConfig(
                hidden_size=2048,
                num_hidden_layers=24,
                num_attention_heads=32,
                max_position_embeddings=2048,
                vocab_size=256,
                intermediate_size=5632,
                n_future_tokens=4
                )
    model = FullMTPLlamaForCausalLM(config=config)
    batch = ["Hello how are ", "The quick brown "]
    input_ids = tokenizer(batch, return_tensors="pt", padding=True, padding_side="left").input_ids
    decoded = blockwise_parallel_decode(
        model=model, 
        input_tokens=input_ids, 
        block_size=model.n_future_tokens, 
        max_len=32, 
        eos_token_id=tokenizer.eos_token_id
        )
    decoded = tokenizer.batch_decode(decoded)
    print(decoded)

if __name__ == "__main__":
    main()
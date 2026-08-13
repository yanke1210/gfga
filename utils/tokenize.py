import random
import torch
from .simple_tokenizer import SimpleTokenizer


def tokenize(caption: str, tokenizer, text_length=77, truncate=True) -> torch.LongTensor:
    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    tokens = [sot_token] + tokenizer.encode(caption) + [eot_token]

    result = torch.zeros(text_length, dtype=torch.long)
    if len(tokens) > text_length:
        if truncate:
            tokens = tokens[:text_length]
            tokens[-1] = eot_token
        else:
            raise RuntimeError(
                f"Input {caption} is too long for context length {text_length}"
            )
    result[:len(tokens)] = torch.tensor(tokens)
    return result

def build_random_masked_tokens_and_labels(tokens,tokenizer):
    """
    Masking some random tokens for Language Model task with probabilities as in the original BERT paper.
    :param tokens: list of int, tokenized sentence.
    :return: (list of int, list of int), masked tokens and related labels for MLM prediction
    """
    mask = tokenizer.encoder["<|mask|>"]
    token_range = list(range(1, len(tokenizer.encoder)-3)) # 1 ~ 49405
    
    labels = []
    for i, token in enumerate(tokens):
        if 0 < token < 49405:
            prob = random.random()
            # mask token with 15% probability
            if prob < 0.15:
                prob /= 0.15
                # 80% randomly change token to mask token
                if prob < 0.8:
                    tokens[i] = mask
                # 10% randomly change token to random token
                elif prob < 0.9:
                    tokens[i] = random.choice(token_range)
                # -> rest 10% randomly keep current token
                # append current token to output (we will predict these later)
                labels.append(token)
            else:
                # no masking token (will be ignored by loss function later)
                labels.append(0)
        else:
            labels.append(0)
    
    if all(l == 0 for l in labels):
        # at least mask 1
        labels[1] = tokens[1]
        tokens[1] = mask
    return torch.tensor(tokens), torch.tensor(labels)
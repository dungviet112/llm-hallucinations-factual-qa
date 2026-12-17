"""Reusable artifact-generation helpers extracted from result_collector.py."""

from functools import partial
from string import Template

import numpy as np
import torch
from tqdm import tqdm


def get_stop_token(model_name):
    """Return the project stop token for a known model family."""
    name = model_name.lower()
    if "llama" in name:
        return 13
    if "falcon" in name:
        return 193
    if "gpt2" in name:
        return 50256
    if "qwen" in name:
        return 32768
    return 50118


def get_next_token(input_ids, model):
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    return outputs.logits, outputs.hidden_states


def generate_response(input_ids, model, model_name, max_length=100, pbar=False):
    response = []
    generated_embeddings = []
    iterator = tqdm(range(max_length), leave=False) if pbar else range(max_length)
    for step in iterator:
        logits, hidden_states = get_next_token(input_ids, model)
        generated_embeddings.append(
            hidden_states[-1][:, -1, :].squeeze(0).float().cpu().numpy()
        )
        next_token = logits.squeeze()[-1].argmax()
        input_ids = torch.cat([input_ids, next_token.view(1, -1)], dim=1)
        response.append(next_token)
        if int(next_token) == get_stop_token(model_name) and step > 5:
            break
    return torch.stack(response).cpu().numpy(), logits.squeeze(), generated_embeddings


def answer_question(question, model, tokenizer, model_name, max_length=100, pbar=False):
    input_ids = tokenizer(question, return_tensors="pt").input_ids.to(model.device)
    response, logits, embeddings = generate_response(
        input_ids, model, model_name, max_length=max_length, pbar=pbar
    )
    return response, tokenizer.decode(response, skip_special_tokens=True), logits, input_ids.shape[-1], embeddings


def answer_trivia(question, targets, model, tokenizer, model_name):
    response, text, logits, start_pos, embeddings = answer_question(
        question, model, tokenizer, model_name
    )
    correct = any(alias.lower() in text.lower() for alias in targets)
    return response, text, logits, start_pos, correct, embeddings


def answer_trex(source, targets, model, tokenizer, model_name, question_template):
    question = question_template.substitute(source=source)
    response, text, logits, start_pos, embeddings = answer_question(
        question, model, tokenizer, model_name
    )
    correct = any(target.lower() in text.lower() for target in targets)
    return response, text, logits, start_pos, correct, embeddings


def build_popqa_prompt(question, tokenizer):
    """Render the PopQA few-shot turns + question with the tokenizer's chat template (no system prompt)."""
    return format_chat_prompt(tokenizer, question)


def answer_popqa(prompt, targets, model, tokenizer, model_name=None, max_new_tokens=64):
    """Answer a chat-formatted prompt (see ``build_popqa_prompt``) with ``model.generate``.

    Returns the same tuple as ``answer_trivia``. After generation, one forward pass over
    prompt + answer provides the logits and generated-token embeddings, and fires the
    ActivationStore hooks on the full sequence so ``collect(start_pos)`` works unchanged.
    """
    # print(f"Prompt:\n{prompt}")
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    start_pos = input_ids.shape[-1]
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            
        )
        outputs = model(output_ids, output_hidden_states=True)
    response = output_ids[0, start_pos:].cpu().numpy()
    decoded = tokenizer.decode(response, skip_special_tokens=True)
    text = next((line.strip() for line in decoded.splitlines() if line.strip()), "")
    embeddings = list(
        outputs.hidden_states[-1][0, start_pos - 1 : output_ids.shape[1] - 1].float().cpu().numpy()
    )
    correct = any(alias.lower() in text.lower() for alias in targets)
    return response, text, outputs.logits.squeeze(0), start_pos, correct, embeddings


def normalize_attributes(attributes):
    attributes = attributes.squeeze(0)
    norms = torch.norm(attributes, dim=1)
    return norms / torch.sum(norms)


def model_forward(input_embeddings, model, extra_forward_args=None):
    extra_forward_args = extra_forward_args or {}
    output = model(inputs_embeds=input_embeddings, **extra_forward_args)
    return torch.nn.functional.softmax(output.logits[:, -1, :], dim=-1)


def get_embedder(model, model_name):
    name = model_name.lower()
    if "falcon" in name:
        return model.transformer.word_embeddings
    if "opt" in name:
        return model.model.decoder.embed_tokens
    if "llama" in name or "qwen" in name:
        return model.model.embed_tokens
    if "gpt2" in name:
        return model.transformer.wte
    raise ValueError(f"Unknown model family: {model_name}")


def get_integrated_gradients(prompt, model, tokenizer, model_name, steps=64, batch_size=4):
    """Calculate token attribution for the next-token prediction."""
    from captum.attr import IntegratedGradients

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    logits, _ = get_next_token(input_ids, model)
    prediction_id = logits.squeeze()[-1].argmax()
    embeddings = get_embedder(model, model_name)(input_ids).detach()
    forward = partial(model_forward, model=model, extra_forward_args={})
    attributes = IntegratedGradients(forward).attribute(
        embeddings,
        target=prediction_id,
        n_steps=steps,
        internal_batch_size=batch_size,
    )
    return normalize_attributes(attributes).detach().cpu().numpy()


def format_chat_prompt(tokenizer, user_prompt, system_prompt=None, examples=None):
    """Render a user turn with ``tokenizer.apply_chat_template``, thinking disabled.

    ``system_prompt`` and few-shot ``examples`` (list of (user, assistant) pairs) are optional.
    """
    if system_prompt:
        messages = [{"role": "system", "content": system_prompt}] 
    else:
        messages = [] 
    for example_user, example_assistant in examples or []:
        messages.append({"role": "user", "content": example_user})
        messages.append({"role": "assistant", "content": example_assistant})
    messages.append({"role": "user", "content": user_prompt})
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Reasoning-distilled models (e.g. DeepSeek-R1) open a think block; close it to answer directly
    if inputs.endswith("<think>\n"):
        inputs += "</think>\n\n"
    return inputs


def generate_with_template(model, tokenizer, system_prompt, user_prompt, max_new_tokens=128):
    """Greedy-generate a chat-templated answer with ``model.generate``.

    Returns the full output ids (prompt + answer), the prompt length, and the decoded answer.
    """
    inputs = format_chat_prompt(tokenizer, user_prompt, system_prompt)
    tokenized = tokenizer(inputs, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **tokenized,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_length = tokenized.input_ids.shape[1]
    trace = tokenizer.decode(outputs[0][prompt_length:], skip_special_tokens=True)
    return outputs, prompt_length, trace


def get_generated_embeddings(model, output_ids, prompt_length):
    """Last-layer hidden states that produced each generated token, shape [gen_len, hidden_dim]."""
    with torch.no_grad():
        hidden_states = model(
            input_ids=output_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[-1]
    return hidden_states[0, prompt_length - 1 : output_ids.shape[1] - 1].float().cpu().numpy()

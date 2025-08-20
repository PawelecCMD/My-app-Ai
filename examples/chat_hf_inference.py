#!/usr/bin/env python3
"""
Czat z Qwen3-Coder przez Hugging Face Inference API.
Wymaga tokena HF w zmiennej środowiskowej HF_TOKEN (patrz: https://huggingface.co/settings/tokens).

Przykład uruchomienia:
  export HF_TOKEN=hf_xxx
  python examples/chat_hf_inference.py \
    --model Qwen/Qwen3-Coder-480B-A35B-Instruct \
    --prompt "Napisz quick sort w Pythonie"

Uwaga: 480B to bardzo duży model – publiczne inference może nie być dostępne bez endpointu.
W razie potrzeby podaj własny Endpoint URL (Hugging Face Inference Endpoints) przez --endpoint-url.
"""
import argparse
import os
import sys
from typing import Optional

from huggingface_hub import InferenceClient
from transformers import AutoTokenizer


def build_chatml(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return text


def get_client(model: str, endpoint_url: Optional[str], token: Optional[str]) -> InferenceClient:
    if endpoint_url:
        return InferenceClient(endpoint_url=endpoint_url, token=token)
    return InferenceClient(model=model, token=token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Coder-480B-A35B-Instruct", help="Nazwa modelu na HF lub nazwa modelu związanego z endpointem")
    parser.add_argument("--prompt", default="write a quick sort algorithm.", help="Treść promptu użytkownika")
    parser.add_argument("--endpoint-url", default=None, help="Opcjonalny URL własnego HF Inference Endpoint")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    if not token:
        print("[BŁĄD] Brak zmiennej środowiskowej HF_TOKEN. Utwórz token na https://huggingface.co/settings/tokens i ustaw: export HF_TOKEN=hf_xxx", file=sys.stderr)
        sys.exit(2)

    print(f"Pobieram tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    chatml = build_chatml(tokenizer, args.prompt)
    print("\nSformatowany input (ChatML):\n")
    print(chatml)

    client = get_client(args.model, args.endpoint_url, token)

    print("\nWysyłam zapytanie do Inference API...\n")
    try:
        # Przekazujemy sformatowany ChatML jako input do generacji tekstu
        completion = client.text_generation(
            prompt=chatml,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stream=False,
            # Wiele hostowanych endpointów oczekuje 'stop' tokenów zgodnych z ChatML.
            # Nie wszystkie implementacje to respektują – w razie potrzeby dostosuj.
            stop=["<|im_end|>"]
        )
    except Exception as e:
        print(f"[BŁĄD] Wywołanie Inference API nie powiodło się: {e}", file=sys.stderr)
        sys.exit(3)

    print("\nOdpowiedź:\n")
    print(completion)


if __name__ == "__main__":
    main()

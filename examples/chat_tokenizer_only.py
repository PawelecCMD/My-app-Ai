#!/usr/bin/env python3
"""
Minimalny przykład użycia Qwen3-Coder na Macu bez ładowania modelu (tylko tokenizer).
- Pobiera tokenizer z HF (domyślnie: Qwen/Qwen3-Coder-480B-A35B-Instruct)
- Formatuje wiadomości przy użyciu chat template
- Nie ładuje ani nie generuje odpowiedzi modelem (bezpieczne na CPU/Mac)

Uruchomienie:
  python examples/chat_tokenizer_only.py --model Qwen/Qwen3-Coder-480B-A35B-Instruct --prompt "Napisz quick sort w Pythonie"
"""
import argparse
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Coder-480B-A35B-Instruct", help="Nazwa modelu/tokenizera na HF")
    parser.add_argument("--prompt", default="write a quick sort algorithm.", help="Treść promptu użytkownika")
    args = parser.parse_args()

    print(f"Pobieram tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    messages = [
        {"role": "user", "content": args.prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\nSformatowany input (ChatML):\n")
    print(text)
    print("\nOK — tokenizer działa poprawnie.")

if __name__ == "__main__":
    main()

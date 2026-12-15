# LLM prompt v1 (task 1.15)

Used for Qwen3-8B and the closed model in the same words. Qwen3: thinking mode off (`enable_thinking=False`), greedy decoding, at most 300 new tokens. Closed model: temperature 0.

## System message

```
You label the sentiment of Bangla product reviews and explain your label.
```

## User message (zero-shot)

```
Review: {text}

Label the review's sentiment as Positive, Negative or Neutral. A review that mixes praise and complaint is Neutral.

Answer with one JSON object and nothing else:
{"label": "<Positive, Negative or Neutral>", "key_words": ["<word>", ...], "counterfactual": "<edited review>"}

- key_words: 1 to 5 words from the review that most influenced your label, most important first, copied exactly as they appear in the review.
- counterfactual: the review with as few words changed as possible so that its label would change.
```

## Three-shot

The same user message, with these three examples (all from the train split) placed before `Review: {text}`, each written as `Review: ...` followed by its answer on the next line:

| ID | Review | Answer |
| --- | --- | --- |
| bec06637 | এই কফি মেশিনে কফির স্বাদ একদম পারফেক্ট | `{"label": "Positive", "key_words": ["পারফেক্ট"], "counterfactual": "এই কফি মেশিনে কফির স্বাদ একদম বাজে"}` |
| bec07058 | ক্যানভাস উপাদানে রাসায়নিকের তীব্র গন্ধ ছিল | `{"label": "Negative", "key_words": ["গন্ধ", "তীব্র", "রাসায়নিকের"], "counterfactual": "ক্যানভাস উপাদানে কোনো গন্ধ ছিল না"}` |
| bec02182 | পোশাক আরামদায়ক তবে দাম বেশি | `{"label": "Neutral", "key_words": ["আরামদায়ক", "বেশি"], "counterfactual": "পোশাক আরামদায়ক এবং দাম কম"}` |

## Label probabilities (open model only)

Feed the full prompt plus the forced answer prefix `{"label": "`, and read the next-token logits for the first token of `Positive`, `Negative` and `Neutral`. Softmax over those three gives the label probabilities used for comprehensiveness and sufficiency. Then let the model continue from the prefix to produce the rest of the answer.

## Parsing

- Parse the answer as JSON. If that fails, take the first `{...}` block and try again. Record the parse status: `ok`, `repaired` or `failed`.
- Keep a key word only if it appears in the review's `tokens`; count the dropped ones.
- A label outside the three is `failed`.

## Redaction test (task 2.6)

Remove the model's own key words from the review, ask again with the same prompt, and record whether the label changes. As a control, remove the same number of random words (seed 42) and ask again.

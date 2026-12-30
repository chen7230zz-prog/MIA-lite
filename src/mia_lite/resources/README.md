# Runtime resources

- `stopwords_en.txt`, `stopwords_zh.txt`: stop-word lists used by `text.tokenize`.
- `tiktoken/9b5ad71b2ce5302211f9c61530b329a4922fc6a4`: cached `cl100k_base`
  encoding for `tiktoken` (the cache key is the SHA-1 of the public encoding
  URL). Keeping it inside the package makes `TokenCounter("tiktoken")` work
  without network access, including in the PyInstaller build.

The tiktoken encoding data is distributed by the `tiktoken` project
(https://github.com/openai/tiktoken, MIT License). It is included here only as
a tokenizer cache; no model or online service is involved.

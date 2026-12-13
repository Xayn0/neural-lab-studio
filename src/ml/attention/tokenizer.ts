import { DEFAULT_ATTENTION_CONFIG } from '../../types/lab';

export const MAX_TOKENS = 24;

const TOKEN_PATTERN = /[\w']+|[.,!?;:()\-+*/=]/g;

/**
 * Whitespace/punctuation tokenizer: words and single punctuation marks, capped at MAX_TOKENS.
 * Empty input falls back to the default sentence so the lab never renders an empty matrix.
 * (This is a word-level toy tokenizer, not a subword/BPE tokenizer as used by real LLMs.)
 */
export function tokenizeSentence(text: string): string[] {
  const matched = text.match(TOKEN_PATTERN);
  if (matched && matched.length > 0) {
    return matched.slice(0, MAX_TOKENS);
  }
  const fallback = DEFAULT_ATTENTION_CONFIG.text.match(TOKEN_PATTERN);
  if (fallback && fallback.length > 0) {
    return fallback.slice(0, MAX_TOKENS);
  }
  return ['Attention'];
}

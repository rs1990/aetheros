//! Splitting text into pieces small enough to embed one at a time.

use std::ops::Range;

/// Byte ranges of `text`, each at most `max` bytes, none empty or starting
/// or ending in whitespace, in order and not overlapping. A piece ends at
/// the last paragraph break in its second half if there is one, else at a
/// line break, a sentence end or a space, and only failing all of these in
/// the middle of a word.
pub fn split(text: &str, max: usize) -> Vec<Range<usize>> {
    let max = max.max(4); // room for any one character
    let mut pieces = Vec::new();
    let mut at = 0;
    loop {
        at += text[at..].len() - text[at..].trim_start().len();
        let rest = &text[at..];
        if rest.is_empty() {
            return pieces;
        }
        let mut end = rest.len().min(max);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        if end < rest.len() {
            let window = &rest[..end];
            let half = end / 2;
            let cut = ["\n\n", "\n", ". ", " "]
                .iter()
                .find_map(|mark| window.rfind(mark).filter(|&i| i >= half).map(|i| i + mark.len()));
            end = cut.unwrap_or(end);
        }
        let piece = rest[..end].trim_end();
        pieces.push(at..at + piece.len());
        at += end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str, max: usize) -> Vec<&str> {
        split(text, max).into_iter().map(|r| &text[r]).collect()
    }

    #[test]
    fn short_and_empty_text() {
        assert_eq!(pieces("", 100), Vec::<&str>::new());
        assert_eq!(pieces(" \n\t ", 100), Vec::<&str>::new());
        assert_eq!(pieces("  one piece \n", 100), ["one piece"]);
        assert_eq!(pieces("exactly ten", 11), ["exactly ten"]);
    }

    #[test]
    fn prefers_paragraphs_then_lines_then_sentences_then_words() {
        let text = "first paragraph here\n\nsecond paragraph here";
        assert_eq!(pieces(text, 30), ["first paragraph here", "second paragraph here"]);
        assert_eq!(
            pieces("line number one\nline number two", 20),
            ["line number one", "line number two"]
        );
        assert_eq!(pieces("One sentence. Another one.", 20), ["One sentence.", "Another one."]);
        assert_eq!(pieces("alpha beta gamma delta", 12), ["alpha beta", "gamma delta"]);
        // A break in the first half would leave a tiny piece: not used.
        assert_eq!(pieces("a\n\nbcdefgh ijklmnop", 12), ["a\n\nbcdefgh", "ijklmnop"]);
    }

    #[test]
    fn unbroken_and_multibyte_text() {
        assert_eq!(pieces("abcdefghij", 4), ["abcd", "efgh", "ij"]);
        // Never cuts inside a character (each is 3 bytes).
        assert_eq!(pieces("日本語のテキスト", 7), ["日本", "語の", "テキ", "スト"]);
    }

    #[test]
    fn pieces_cover_all_text_in_order_within_the_limit() {
        let text = "Lorem ipsum dolor sit amet. ".repeat(200) + "\n\n" + &"x".repeat(5000);
        let ranges = split(&text, 300);
        let mut last = 0;
        for range in &ranges {
            assert!(range.start >= last && range.end > range.start && range.len() <= 300);
            assert!(text[last..range.start].trim().is_empty(), "nothing but whitespace is skipped");
            last = range.end;
        }
        assert!(text[last..].trim().is_empty());
    }
}

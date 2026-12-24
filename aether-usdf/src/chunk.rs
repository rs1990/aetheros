//! Splitting text into pieces to embed one at a time.
//!
//! A vector describes its piece as a whole, so a piece should be about one
//! thing: pieces follow the text's paragraphs. Packing several paragraphs
//! into one piece hides each of them from a search.

use std::ops::Range;

/// Byte ranges of `text` to embed, in order and not overlapping, none
/// empty or longer than `max` bytes.
///
/// Each paragraph (text between blank lines) is a piece. A paragraph over
/// `max` is cut at a line break in its second half if there is one, else
/// at a sentence end or a space, and only failing these inside a word. A
/// piece shorter than `min` (a heading, a list item) is joined with what
/// follows it, as long as the result fits in `max`.
pub fn split(text: &str, min: usize, max: usize) -> Vec<Range<usize>> {
    let max = max.max(4); // room for any one character
    let mut pieces: Vec<Range<usize>> = Vec::new();
    for paragraph in paragraphs(text) {
        for part in cut(text, paragraph, max) {
            match pieces.last_mut() {
                Some(last) if last.len() < min && part.end - last.start <= max => {
                    last.end = part.end
                }
                _ => pieces.push(part),
            }
        }
    }
    pieces
}

/// The paragraphs of `text`: runs of lines with no blank line between
/// them, without surrounding whitespace.
fn paragraphs(text: &str) -> Vec<Range<usize>> {
    let mut found = Vec::new();
    let (mut start, mut end, mut at) = (None, 0, 0);
    for line in text.split_inclusive('\n') {
        if line.trim().is_empty() {
            if let Some(start) = start.take() {
                found.push(start..end);
            }
        } else {
            start = start.or(Some(at + line.len() - line.trim_start().len()));
            end = at + line.trim_end().len();
        }
        at += line.len();
    }
    found.extend(start.map(|start| start..end));
    found
}

/// `range` of `text` in parts of at most `max` bytes.
fn cut(text: &str, range: Range<usize>, max: usize) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let mut at = range.start;
    loop {
        let rest = &text[at..range.end];
        at += rest.len() - rest.trim_start().len();
        let rest = rest.trim_start();
        if rest.is_empty() {
            return parts;
        }
        let mut end = rest.len().min(max);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        if end < rest.len() {
            let window = &rest[..end];
            let half = end / 2;
            let mark = ["\n", ". ", " "]
                .iter()
                .find_map(|mark| window.rfind(mark).filter(|&i| i >= half).map(|i| i + mark.len()));
            end = mark.unwrap_or(end);
        }
        parts.push(at..at + rest[..end].trim_end().len());
        at += end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str, min: usize, max: usize) -> Vec<&str> {
        split(text, min, max).into_iter().map(|r| &text[r]).collect()
    }

    #[test]
    fn short_and_empty_text() {
        assert_eq!(pieces("", 0, 100), Vec::<&str>::new());
        assert_eq!(pieces(" \n\t \n\n", 0, 100), Vec::<&str>::new());
        assert_eq!(pieces("  one piece \n", 0, 100), ["one piece"]);
        assert_eq!(pieces("exactly ten", 0, 11), ["exactly ten"]);
    }

    #[test]
    fn each_paragraph_is_a_piece() {
        let text = "first paragraph\nstill the first\n\nsecond one\n \t\n\r\n  third, indented  \n";
        assert_eq!(
            pieces(text, 0, 100),
            ["first paragraph\nstill the first", "second one", "third, indented"]
        );
        // Paragraphs are not packed together even when they would fit.
        assert_eq!(pieces("aaaa bbbb\n\ncccc dddd", 5, 100), ["aaaa bbbb", "cccc dddd"]);
    }

    #[test]
    fn short_pieces_join_what_follows() {
        let text = "Heading\n\nThe paragraph under the heading.\n\nAnother paragraph, long enough.";
        assert_eq!(
            pieces(text, 10, 100),
            ["Heading\n\nThe paragraph under the heading.", "Another paragraph, long enough."]
        );
        // Several short ones accumulate until the piece is long enough.
        assert_eq!(pieces("a\n\nb\n\nc\n\nd\n\ne", 4, 100), ["a\n\nb", "c\n\nd", "e"]);
        // Not beyond the limit.
        assert_eq!(
            pieces("tiny\n\nthis one is too long to join", 10, 20),
            ["tiny", "this one is too", "long to join"]
        );
    }

    #[test]
    fn long_paragraphs_are_cut_at_lines_then_sentences_then_words() {
        assert_eq!(
            pieces("line number one\nline number two", 0, 20),
            ["line number one", "line number two"]
        );
        assert_eq!(pieces("One sentence. Another one.", 0, 20), ["One sentence.", "Another one."]);
        assert_eq!(pieces("alpha beta gamma delta", 0, 12), ["alpha beta", "gamma delta"]);
        // A break in the first half would leave a tiny part: not used.
        assert_eq!(pieces("a bcdefgh ijklmnop", 0, 12), ["a bcdefgh", "ijklmnop"]);
        assert_eq!(pieces("abcdefghij", 0, 4), ["abcd", "efgh", "ij"]);
        // Never inside a character (each is 3 bytes).
        assert_eq!(pieces("日本語のテキスト", 0, 7), ["日本", "語の", "テキ", "スト"]);
    }

    #[test]
    fn pieces_cover_all_text_in_order_within_the_limit() {
        let text = "Lorem ipsum dolor sit amet. ".repeat(200)
            + "\n\n"
            + &"x".repeat(5000)
            + "\n\nshort\n\n"
            + &"word ".repeat(300);
        for (min, max) in [(0, 300), (100, 300), (300, 300), (1000, 50)] {
            let ranges = split(&text, min, max);
            let mut last = 0;
            for range in &ranges {
                assert!(range.start >= last && range.end > range.start && range.len() <= max);
                assert!(text[last..range.start].trim().is_empty(), "only whitespace is skipped");
                last = range.end;
            }
            assert!(text[last..].trim().is_empty());
        }
    }
}

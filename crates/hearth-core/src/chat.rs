// Spelled with escapes: these are the model's control markers (the opening
// "think" tag and its closing form), not prose, and escaping keeps them
// byte-exact whatever renders this file.
const THINK_OPEN: &str = "\u{3c}think\u{3e}";
const THINK_CLOSE: &str = "\u{3c}/think\u{3e}";

/// State machine for filtering a model's reasoning markers out of a stream of
/// text tokens, so only the answer reaches the user.
///
/// Handles both:
/// - Standard models that emit the opener and closer inline in text tokens
/// - Models (like Bonsai) that emit the opener as a separate special token
///
/// Usage:
/// ```ignore
/// let mut filter = ThinkFilter::new();
/// for token in token_stream {
///     let clean = filter.process(&token);
///     if !clean.is_empty() {
///         output(clean);
///     }
/// }
/// ```
pub struct ThinkFilter {
    in_think: bool,
}

impl ThinkFilter {
    pub fn new() -> Self {
        Self { in_think: false }
    }

    /// Process a single text token, returning only the text that should be
    /// shown to the user (reasoning content is stripped).
    ///
    /// A token may carry more than one marker — a whole `opener + reasoning +
    /// closer` block arrives as a single token on several 1-bit models — so
    /// every marker in the token is consumed rather than only the first one
    /// found: stopping at the opener would leave the answer behind the closer
    /// classified as reasoning.
    pub fn process(&mut self, token: &str) -> String {
        let mut visible = String::new();
        let mut rest = token;
        loop {
            if self.in_think {
                match rest.find(THINK_CLOSE) {
                    Some(pos) => {
                        self.in_think = false;
                        rest = &rest[pos + THINK_CLOSE.len()..];
                    }
                    None => return visible,
                }
            } else {
                match rest.find(THINK_OPEN) {
                    Some(pos) => {
                        visible.push_str(&rest[..pos]);
                        self.in_think = true;
                        rest = &rest[pos + THINK_OPEN.len()..];
                    }
                    None => {
                        visible.push_str(rest);
                        return visible;
                    }
                }
            }
        }
    }
}

impl Default for ThinkFilter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tags arrive as whole tokens from the models this filter serves, so a
    /// block spans several tokens while each marker is contained in one.
    #[test]
    fn reasoning_is_stripped_across_tokens() {
        let mut filter = ThinkFilter::new();
        assert_eq!(filter.process("Hello"), "Hello");
        assert_eq!(filter.process(THINK_OPEN), "");
        assert_eq!(filter.process("let me think about it"), "");
        assert_eq!(filter.process(THINK_CLOSE), "");
        assert_eq!(filter.process("Hello there"), "Hello there");
    }

    /// Regression: one token that opens *and* closes a block used to lose the
    /// answer that follows the closer, because only the first marker in the
    /// token was looked at.
    #[test]
    fn one_token_round_trip_keeps_the_answer() {
        let mut filter = ThinkFilter::new();
        let token = format!("hi{}why{}there", THINK_OPEN, THINK_CLOSE);
        assert_eq!(filter.process(&token), "hithere");
        assert_eq!(filter.process(" and more"), " and more");
    }

    #[test]
    fn text_without_markers_passes_through() {
        let mut filter = ThinkFilter::new();
        assert_eq!(filter.process("plain reply"), "plain reply");
        assert!(!filter.in_think);
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroUsize;

use thiserror_ext::AsReport as _;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::utils::truncation::truncate_encodings;
use tokenizers::{Encoding, PostProcessor as _, Tokenizer, TruncationParams, TruncationStrategy};

use crate::Result;

/// Original-text prefix and its encoding before pair post-processing.
#[derive(Clone)]
pub struct PairSegment<'a> {
    pub text: &'a str,
    encoding: Encoding,
}

/// Encodes query/document pairs using the checkpoint's pair post-processor.
pub struct PairTokenizer {
    tokenizer: Tokenizer,
    post_processor: Option<PostProcessorWrapper>,
}

impl PairTokenizer {
    /// Use the resolved tokenizer. Transformers can override a checkpoint's
    /// serialized pre-tokenizer and normalizer during model loading.
    pub fn new(mut tokenizer: Tokenizer) -> Self {
        tokenizer.with_truncation(None).expect("clearing truncation cannot fail");
        tokenizer.with_padding(None);
        // Encode segments independently so one query can be reused across documents.
        let post_processor = tokenizer.get_post_processor().cloned();
        tokenizer.with_post_processor(None::<PostProcessorWrapper>);
        Self {
            tokenizer,
            post_processor,
        }
    }

    /// Return the retained text and its encoding before pair post-processing.
    /// A token limit keeps an original-text prefix, matching `truncate_text_to_tokens`.
    pub fn segment<'a>(
        &self,
        mut text: &'a str,
        limit: Option<NonZeroUsize>,
    ) -> Result<PairSegment<'a>> {
        loop {
            let encoding = if limit.is_some() {
                self.tokenizer.encode(text, false)
            } else {
                self.tokenizer.encode_fast(text, false)
            }
            .map_err(|err| backend!("encoding scoring input: {}", err.as_report()))?;
            let Some(limit) = limit.filter(|n| n.get() < encoding.len()) else {
                return Ok(PairSegment { text, encoding });
            };
            let offsets = encoding.get_offsets();
            let n = limit.get();
            let end = offsets[n - 1].1.min(offsets[n].0).min(text.len().saturating_sub(1));
            text = &text[..text.floor_char_boundary(end)];
        }
    }

    /// Apply the pair's combined token budget, then the native separator and
    /// segment-ID rules. The result contains one window for scoring.
    pub fn pair(
        &self,
        query: PairSegment<'_>,
        document: PairSegment<'_>,
        add_special_tokens: bool,
        truncation: Option<(usize, TruncationStrategy)>,
    ) -> Result<Encoding> {
        let query = query.encoding;
        // Transformers treats an empty text_pair as a single input. A nonempty
        // string that tokenizes to zero tokens still receives pair separators.
        let document = (!document.text.is_empty()).then(|| {
            let mut encoding = document.encoding;
            encoding.set_type_ids(vec![1; encoding.len()]);
            encoding
        });
        let (mut query, mut document) = if let Some((max_length, strategy)) = truncation {
            let added = self
                .post_processor
                .as_ref()
                .filter(|_| add_special_tokens)
                .map_or(0, |p| p.added_tokens(document.is_some()));
            let max_length = max_length.checked_sub(added).ok_or_else(|| {
                backend!("pair token budget {max_length} cannot fit {added} special tokens")
            })?;
            truncate_encodings(
                query,
                document,
                &TruncationParams {
                    max_length,
                    strategy,
                    ..Default::default()
                },
            )
            .map_err(|err| backend!("truncating scoring input: {}", err.as_report()))?
        } else {
            (query, document)
        };
        // The post-processor would otherwise generate combinations of overflow windows.
        query.set_overflowing(Vec::new());
        if let Some(doc) = &mut document {
            doc.set_overflowing(Vec::new());
        }
        if let Some(processor) = &self.post_processor {
            processor.process(query, document, add_special_tokens)
        } else {
            self.tokenizer.post_process(query, document, add_special_tokens)
        }
        .map_err(|err| backend!("encoding scoring pair: {}", err.as_report()))
    }
}

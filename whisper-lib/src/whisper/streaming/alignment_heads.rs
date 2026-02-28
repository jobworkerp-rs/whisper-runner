// Alignment heads table for each Whisper model variant.
// Ported from WhisperLiveKit's _ALIGNMENT_HEADS (base85-encoded boolean masks).

/// Returns the alignment head indices (layer_idx, head_idx) for a given model name.
/// These heads are highly correlated to word-level timing alignment.
pub fn get_alignment_heads(model_name: &str) -> Option<Vec<(usize, usize)>> {
    // Normalize model name: strip path prefixes, lowercase
    let name = model_name
        .rsplit('/')
        .next()
        .unwrap_or(model_name)
        .to_lowercase();
    let name = name.as_str();

    let heads: &[(usize, usize)] = match name {
        "tiny.en" => &[
            (1, 0),
            (2, 0),
            (2, 5),
            (3, 0),
            (3, 1),
            (3, 2),
            (3, 3),
            (3, 4),
        ],
        "tiny" => &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
        "base.en" => &[(3, 3), (4, 7), (5, 1), (5, 5), (5, 7)],
        "base" => &[
            (3, 1),
            (4, 2),
            (4, 3),
            (4, 7),
            (5, 1),
            (5, 2),
            (5, 4),
            (5, 6),
        ],
        "small.en" => &[
            (6, 6),
            (7, 0),
            (7, 3),
            (7, 8),
            (8, 2),
            (8, 5),
            (8, 7),
            (9, 0),
            (9, 4),
            (9, 8),
            (9, 10),
            (10, 0),
            (10, 1),
            (10, 2),
            (10, 3),
            (10, 6),
            (10, 11),
            (11, 2),
            (11, 4),
        ],
        "small" => &[
            (5, 3),
            (5, 9),
            (8, 0),
            (8, 4),
            (8, 7),
            (8, 8),
            (9, 0),
            (9, 7),
            (9, 9),
            (10, 5),
        ],
        "medium.en" => &[
            (11, 4),
            (14, 1),
            (14, 12),
            (14, 14),
            (15, 4),
            (16, 0),
            (16, 4),
            (16, 9),
            (17, 12),
            (17, 14),
            (18, 7),
            (18, 10),
            (18, 15),
            (20, 0),
            (20, 3),
            (20, 9),
            (20, 14),
            (21, 12),
        ],
        "medium" => &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
        "large-v1" | "large_v1" => &[
            (9, 19),
            (11, 2),
            (11, 4),
            (11, 17),
            (22, 7),
            (22, 11),
            (22, 17),
            (23, 2),
            (23, 15),
        ],
        "large-v2" | "large_v2" => &[
            (10, 12),
            (13, 17),
            (16, 11),
            (16, 12),
            (16, 13),
            (17, 15),
            (17, 16),
            (18, 4),
            (18, 11),
            (18, 19),
            (19, 11),
            (21, 2),
            (21, 3),
            (22, 3),
            (22, 9),
            (22, 12),
            (23, 5),
            (23, 7),
            (23, 13),
            (25, 5),
            (26, 1),
            (26, 12),
            (27, 15),
        ],
        "large-v3" | "large_v3" | "large" => &[
            (7, 0),
            (10, 17),
            (12, 18),
            (13, 12),
            (16, 1),
            (17, 14),
            (19, 11),
            (21, 4),
            (24, 1),
            (25, 6),
        ],
        "large-v3-turbo" | "large_v3_turbo" | "turbo" => {
            &[(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
        }
        _ => return None,
    };
    Some(heads.to_vec())
}

/// Fallback: use the last half of decoder layers, all heads.
pub fn fallback_alignment_heads(n_decoder_layers: usize, n_heads: usize) -> Vec<(usize, usize)> {
    let start_layer = n_decoder_layers / 2;
    let mut heads = Vec::new();
    for layer in start_layer..n_decoder_layers {
        for head in 0..n_heads {
            heads.push((layer, head));
        }
    }
    heads
}

/// Extract unique layer indices from alignment heads.
pub fn alignment_layer_indices(heads: &[(usize, usize)]) -> Vec<usize> {
    let mut layers: Vec<usize> = heads.iter().map(|(l, _)| *l).collect();
    layers.sort_unstable();
    layers.dedup();
    layers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_known_models() {
        assert!(get_alignment_heads("tiny").is_some());
        assert!(get_alignment_heads("base").is_some());
        assert!(get_alignment_heads("small").is_some());
        assert!(get_alignment_heads("medium").is_some());
        assert!(get_alignment_heads("large-v2").is_some());
        assert!(get_alignment_heads("large-v3").is_some());
        assert!(get_alignment_heads("large-v3-turbo").is_some());
    }

    #[test]
    fn test_unknown_model() {
        assert!(get_alignment_heads("unknown-model").is_none());
    }

    #[test]
    fn test_fallback() {
        let heads = fallback_alignment_heads(4, 6);
        // Last half of 4 layers = layers 2,3; 6 heads each = 12
        assert_eq!(heads.len(), 12);
        assert_eq!(heads[0], (2, 0));
        assert_eq!(heads[11], (3, 5));
    }

    #[test]
    fn test_alignment_layer_indices() {
        let heads = vec![(3, 1), (3, 5), (5, 2), (7, 0)];
        assert_eq!(alignment_layer_indices(&heads), vec![3, 5, 7]);
    }
}

//! The expert popularity rankings this Component serves through the
//! contract's `expert-priors` export (`magnetar:model-component-graph@1.20.0`).
//!
//! A ranking orders every `(layer, expert)` pair of one mixture-of-experts
//! checkpoint from the most routed to the least. A Runtime may hand it to a
//! Provider so that a cold expert cache starts with the pairs a conversation
//! is likely to need, instead of an empty one. It is advisory: it never
//! changes a result, only which experts are resident first.
//!
//! The three rankings below were measured by the Strata project on its own
//! calibration prompts and are bundled unchanged (MIT, see
//! `data/strata/LICENSE-Strata-MIT.txt`). They are keyed by the checkpoint's
//! shape, the layer count and the routed experts per layer, because that is
//! what `model-config` declares; a checkpoint of the same shape that routes
//! differently gets a ranking that costs it a worse cold start and nothing
//! else. Rankings for other checkpoints are computed from routing traces and
//! added here, not edited in place.
//!
//! The file format (`STRP`, version 1) is Strata's: the magic, five
//! little-endian `u32` (version, layers, experts per layer, slots, pairs),
//! then `pairs` entries of two little-endian `u16` (layer, expert), the most
//! routed first, then one `i32` per `(layer, expert)` giving the pair's rank
//! (the inverse permutation, `-1` for an unranked pair). Only the pairs are
//! read here.

/// One bundled ranking: the checkpoint shape it belongs to, its bytes and
/// where it came from.
struct Bundled {
    layers: u32,
    experts_per_layer: u32,
    bytes: &'static [u8],
    source: &'static str,
}

const BUNDLED: &[Bundled] = &[
    Bundled {
        layers: 48,
        experts_per_layer: 512,
        bytes: include_bytes!("../data/strata/flash-next-48x512.strp"),
        source: "Strata terminal/data/expert-profile.bin, Qwen3.8-Flash-Next, 48 layers of 512 \
                 experts, sha256 8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf, \
                 MIT, (c) 2026 Niko1221 and the Strata contributors",
    },
    Bundled {
        layers: 48,
        experts_per_layer: 256,
        bytes: include_bytes!("../data/strata/coder-48x256.strp"),
        source: "Strata terminal/data/expert-profile-coder.bin, the pruned Coder checkpoint, 48 \
                 layers of 256 experts, \
                 sha256 a514661124d5305effe9c1bcecff7dc069af398b2b19ff9d11628a2cad0a8915, \
                 MIT, (c) 2026 Niko1221 and the Strata contributors",
    },
    Bundled {
        layers: 40,
        experts_per_layer: 256,
        bytes: include_bytes!("../data/strata/qwen36-35b-a3b-40x256.strp"),
        source: "Strata terminal/data/qwen4_strp_ranks.bin, Qwen3.6-35B-A3B, 40 layers of 256 \
                 experts, sha256 0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628, \
                 MIT, (c) 2026 Niko1221 and the Strata contributors",
    },
];

/// A ranking ready to hand to the Runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranking {
    /// Decoder layers of the checkpoint.
    pub layers: u32,
    /// Routed experts of each layer.
    pub experts_per_layer: u32,
    /// `layer << 16 | expert`, the most routed pair first.
    pub pairs: Vec<u32>,
    /// Where the ranking comes from.
    pub source: &'static str,
}

/// Why a `STRP` file was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RankingError {
    /// Shorter than its header, or than the pairs the header declares.
    Truncated,
    /// The first four bytes are not `STRP`.
    BadMagic,
    /// A version other than 1.
    UnknownVersion(u32),
    /// A layer or expert count that does not fit the 16-bit halves of a pair,
    /// or a pair count above `layers * experts per layer`.
    BadShape,
    /// A pair outside the declared layers and experts, or a pair twice.
    BadPair { rank: usize },
}

impl core::fmt::Display for RankingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Truncated => f.write_str("the ranking is shorter than it declares"),
            Self::BadMagic => f.write_str("the ranking does not start with STRP"),
            Self::UnknownVersion(version) => write!(f, "unknown ranking version {version}"),
            Self::BadShape => f.write_str("the ranking's shape is inconsistent"),
            Self::BadPair { rank } => {
                write!(f, "the pair at rank {rank} is out of range or repeated")
            }
        }
    }
}

impl core::error::Error for RankingError {}

fn word(bytes: &[u8], at: usize) -> Result<u32, RankingError> {
    bytes
        .get(at..at + 4)
        .map(|slice| u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        .ok_or(RankingError::Truncated)
}

/// The shape and the pairs of a `STRP` file, every pair checked against the
/// declared layers and experts and against the pairs before it.
pub fn parse(bytes: &[u8]) -> Result<(u32, u32, Vec<u32>), RankingError> {
    if bytes.get(..4).ok_or(RankingError::Truncated)? != b"STRP" {
        return Err(RankingError::BadMagic);
    }
    let version = word(bytes, 4)?;
    if version != 1 {
        return Err(RankingError::UnknownVersion(version));
    }
    let (layers, experts) = (word(bytes, 8)?, word(bytes, 12)?);
    let pairs = word(bytes, 20)? as usize;
    if layers == 0 || experts == 0 || layers > 0x1_0000 || experts > 0x1_0000 {
        return Err(RankingError::BadShape);
    }
    if pairs > (layers as usize) * (experts as usize) {
        return Err(RankingError::BadShape);
    }
    let body = bytes
        .get(24..24 + 4 * pairs)
        .ok_or(RankingError::Truncated)?;
    let mut seen = vec![false; (layers as usize) * (experts as usize)];
    let mut ranked = Vec::with_capacity(pairs);
    for (rank, entry) in body.as_chunks::<4>().0.iter().enumerate() {
        let layer = u32::from(u16::from_le_bytes([entry[0], entry[1]]));
        let expert = u32::from(u16::from_le_bytes([entry[2], entry[3]]));
        if layer >= layers || expert >= experts {
            return Err(RankingError::BadPair { rank });
        }
        let slot = (layer as usize) * (experts as usize) + expert as usize;
        if std::mem::replace(&mut seen[slot], true) {
            return Err(RankingError::BadPair { rank });
        }
        ranked.push(layer << 16 | expert);
    }
    Ok((layers, experts, ranked))
}

/// The bundled ranking of a checkpoint with `layers` decoder layers and
/// `experts_per_layer` routed experts in each, `None` when none is bundled
/// for that shape (the Runtime then starts the cache without a prior).
pub fn priors_for(layers: u32, experts_per_layer: u32) -> Option<Ranking> {
    let bundled = BUNDLED
        .iter()
        .find(|entry| entry.layers == layers && entry.experts_per_layer == experts_per_layer)?;
    // The bundled files are checked by the tests below; a file that failed
    // here would be a build of this Component that was never tested.
    let (layers, experts_per_layer, pairs) = parse(bundled.bytes).ok()?;
    Some(Ranking {
        layers,
        experts_per_layer,
        pairs,
        source: bundled.source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn every_bundled_ranking_parses_and_covers_every_pair_once() {
        for entry in BUNDLED {
            let (layers, experts, pairs) = parse(entry.bytes).expect(entry.source);
            assert_eq!((layers, experts), (entry.layers, entry.experts_per_layer));
            assert_eq!(
                pairs.len(),
                (layers * experts) as usize,
                "{}: a complete ranking",
                entry.source
            );
        }
    }

    #[test]
    fn every_bundled_ranking_agrees_with_its_own_rank_table() {
        for entry in BUNDLED {
            let (layers, experts, pairs) = parse(entry.bytes).unwrap();
            let table = 24 + 4 * pairs.len();
            assert_eq!(
                entry.bytes.len(),
                table + (layers * experts) as usize * 4,
                "{}: the rank table follows the pairs",
                entry.source
            );
            for (rank, pair) in pairs.iter().enumerate() {
                let (layer, expert) = (pair >> 16, pair & 0xFFFF);
                let at = table + 4 * ((layer * experts + expert) as usize);
                let stored = i32::from_le_bytes(entry.bytes[at..at + 4].try_into().unwrap());
                assert_eq!(
                    stored as usize, rank,
                    "{}: pair ({layer}, {expert})",
                    entry.source
                );
            }
        }
    }

    #[test]
    fn the_bundled_files_are_the_ones_the_source_says() {
        for entry in BUNDLED {
            let digest = hex(entry.bytes);
            assert!(
                entry.source.contains(&digest),
                "{}: sha256 {digest} is not the one in `source`",
                entry.source
            );
        }
    }

    #[test]
    fn a_ranking_is_found_by_the_shape_of_the_checkpoint() {
        let flash = priors_for(48, 512).expect("Qwen3.8-Flash-Next");
        assert_eq!((flash.layers, flash.experts_per_layer), (48, 512));
        assert_eq!(flash.pairs.len(), 24_576);
        assert!(flash.source.contains("Qwen3.8-Flash-Next"));
        assert_eq!(
            priors_for(40, 256).expect("Qwen3.6-35B-A3B").pairs.len(),
            10_240
        );
        assert_eq!(priors_for(48, 256).expect("Coder").pairs.len(), 12_288);
        assert!(priors_for(48, 128).is_none());
        assert!(priors_for(0, 0).is_none());
    }

    #[test]
    fn a_damaged_ranking_is_refused() {
        let good = BUNDLED[0].bytes;
        assert_eq!(parse(&good[..3]), Err(RankingError::Truncated));
        let mut bad = good.to_vec();
        bad[0] = b'X';
        assert_eq!(parse(&bad), Err(RankingError::BadMagic));
        let mut bad = good.to_vec();
        bad[4] = 2;
        assert_eq!(parse(&bad), Err(RankingError::UnknownVersion(2)));
        assert_eq!(parse(&good[..100]), Err(RankingError::Truncated));
        // The first pair out of range.
        let mut bad = good.to_vec();
        bad[24..26].copy_from_slice(&48_u16.to_le_bytes());
        assert_eq!(parse(&bad), Err(RankingError::BadPair { rank: 0 }));
        // The second pair a repeat of the first.
        let mut bad = good.to_vec();
        let first: [u8; 4] = bad[24..28].try_into().unwrap();
        bad[28..32].copy_from_slice(&first);
        assert_eq!(parse(&bad), Err(RankingError::BadPair { rank: 1 }));
        // More pairs than the shape holds.
        let mut bad = good.to_vec();
        bad[20..24].copy_from_slice(&(48 * 512 + 1_u32).to_le_bytes());
        assert_eq!(parse(&bad), Err(RankingError::BadShape));
    }
}

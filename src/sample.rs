//! Picking the next token by the scores the model gives to all of them.
//!
//! At temperature 0 it is the token with the highest score, every time. Otherwise it is drawn
//! at random by the probabilities the scores stand for (their softmax). Up to three cuts drop
//! the unlikely tokens first, and then the temperature sharpens or evens out the probabilities
//! of those left. That is the order llama.cpp goes in unless told otherwise, so the same
//! settings mean the same thing in both.
//!
//! Every cut keeps the likeliest tokens down to some score, so all of them together come down
//! to one lowest score, and the vocabulary never has to be put in order. That matters: sorting
//! the 152 thousand scores of a Qwen2.5 model takes 2 ms, and a GeForce RTX 5080 computes them
//! for the 0.5B in 1.5.

use crate::cpu::argmax;
use crate::gpu::Res;
use std::hash::{BuildHasher, Hasher, RandomState};

/// How the next token is picked.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 picks the likeliest token every time, whatever the rest says. 1 draws by the model's
    /// own probabilities; below 1 the likely tokens gain, above 1 the unlikely ones do.
    pub temp: f32,
    /// Draw from this many likeliest tokens; 0 for all of them.
    pub top_k: usize,
    /// Draw from the fewest likeliest tokens whose probabilities add up to this; 1 for all of
    /// them. The probabilities are those among the tokens top-k has left.
    pub top_p: f32,
    /// Draw from the tokens at least this many times as probable as the likeliest one; 0 for all.
    pub min_p: f32,
    /// Where the random numbers start; None for another place every time.
    pub seed: Option<u64>,
}

/// Picks tokens one after another. The same settings, seed and scores give the same tokens.
pub struct Sampler {
    how: Sampling,
    seed: u64,
    random: Random,
    /// The scores the cuts are worked out on. It outlives a token, like `kept`, only to reuse
    /// the memory.
    room: Vec<f32>,
    /// The tokens to draw from with their weights: probabilities as multiples of the likeliest one's.
    kept: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(how: Sampling) -> Res<Self> {
        if !how.temp.is_finite() || how.temp < 0.0 {
            return Err(format!("the temperature must be 0 or more, got {}", how.temp));
        }
        for (name, share) in [("top-p", how.top_p), ("min-p", how.min_p)] {
            if !(0.0..=1.0).contains(&share) {
                return Err(format!("{name} must be a number from 0 to 1, got {share}"));
            }
        }
        // The standard library keys its hash tables from the system's random numbers. Half of
        // the 64 bits is plenty, and easier to type again.
        let seed = how.seed.unwrap_or_else(|| RandomState::new().build_hasher().finish() >> 32);
        Ok(Self { how, seed, random: Random(seed), room: Vec::new(), kept: Vec::new() })
    }

    /// The settings in one line, with the seed that repeats the run; None when nothing is random.
    pub fn describe(&self) -> Option<String> {
        let Sampling { temp, top_k, top_p, min_p, .. } = self.how;
        if temp == 0.0 {
            return None;
        }
        let mut text = format!("temperature {temp}");
        if top_k > 0 {
            text += &format!(", top-k {top_k}");
        }
        if top_p < 1.0 {
            text += &format!(", top-p {top_p}");
        }
        if min_p > 0.0 {
            text += &format!(", min-p {min_p}");
        }
        Some(format!("{text}, seed {}", self.seed))
    }

    /// The next token, by the scores of all of them.
    pub fn pick(&mut self, scores: &[f32]) -> u32 {
        let best = argmax(scores);
        if self.how.temp == 0.0 {
            return best;
        }
        let total = self.gather(scores, scores[best as usize]);
        // the weights laid end to end, and a random point somewhere along them
        let mut point = self.random.fraction() * total;
        for &(id, weight) in &self.kept {
            point -= weight as f64;
            if point < 0.0 {
                return id;
            }
        }
        best // the point is past the end only by rounding, or when the scores are not numbers
    }

    /// Fills `kept` with what the cuts leave and gives the sum of the weights. `top` is the
    /// highest score.
    fn gather(&mut self, scores: &[f32], top: f32) -> f64 {
        let lowest = self.lowest_kept(scores, top);
        let mut total = 0.0;
        self.kept.clear();
        for (id, &score) in scores.iter().enumerate() {
            if score >= lowest {
                let weight = ((score - top) / self.how.temp).exp();
                total += weight as f64;
                self.kept.push((id as u32, weight));
            }
        }
        total
    }

    /// The lowest score that stays after all the cuts.
    fn lowest_kept(&mut self, scores: &[f32], top: f32) -> f32 {
        let Sampling { top_k, top_p, min_p, .. } = self.how;
        let mut lowest = top + min_p.ln(); // no limit without min-p: the logarithm of 0 is minus infinity
        let cut_k = top_k > 0 && top_k < scores.len();
        if !cut_k && top_p == 1.0 {
            return lowest;
        }
        let likeliest_first = |a: &f32, b: &f32| b.total_cmp(a);
        let room = &mut self.room;
        room.clear();
        room.extend_from_slice(scores);
        if cut_k {
            let (_, last, _) = room.select_nth_unstable_by(top_k - 1, likeliest_first);
            lowest = lowest.max(*last);
            room.truncate(top_k);
        }
        if top_p < 1.0 {
            let (share, weight) = (top_p as f64, |score: f32| (score - top).exp() as f64);
            let total: f64 = room.iter().map(|s| weight(*s)).sum();
            // All the tokens under this weight put together weigh less than the cut takes away,
            // so it takes away every one of them, and only the others need sorting: on real
            // scores a few hundred to a few thousand.
            let light = (1.0 - share) * total / room.len() as f64;
            let floor = top + light.ln() as f32;
            room.retain(|s| *s >= floor);
            room.sort_unstable_by(likeliest_first);
            let mut sum = 0.0;
            for score in room {
                sum += weight(*score);
                if sum >= share * total {
                    lowest = lowest.max(*score);
                    break;
                }
            }
        }
        lowest
    }
}

/// SplitMix64 (Steele, Lea and Flood, 2014): a counter whose every value is scrambled. Small,
/// and even enough for drawing tokens.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 up to but not including 1.
    fn fraction(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No cuts, the model's own probabilities, a fixed seed.
    const PLAIN: Sampling = Sampling { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: Some(7) };

    /// Scores that stand for these probabilities. What is added to all of them changes nothing.
    fn scores(probabilities: &[f32]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln() + 3.0).collect()
    }

    /// The tokens left to draw from, in the order of their ids.
    fn kept(how: Sampling, scores: &[f32]) -> Vec<u32> {
        let mut sampler = Sampler::new(how).unwrap();
        sampler.gather(scores, scores[argmax(scores) as usize]);
        sampler.kept.iter().map(|(id, _)| *id).collect()
    }

    /// Scores without a pattern, a new set for every `n`, spread like a model's.
    fn made_up(n: u64, len: usize) -> Vec<f32> {
        let mut random = Random(n);
        (0..len).map(|_| ((1.0 - random.fraction()).ln() * -4.0 - 6.0) as f32).collect()
    }

    #[test]
    fn the_same_seed_gives_the_same_tokens() {
        let how = Sampling { temp: 0.8, top_k: 40, top_p: 0.95, min_p: 0.02, seed: Some(42) };
        let answer = |how: Sampling| -> Vec<u32> {
            let mut sampler = Sampler::new(how).unwrap();
            (0..200).map(|n| sampler.pick(&made_up(n, 1000))).collect()
        };
        assert_eq!(answer(how), answer(how));
        assert_ne!(answer(how), answer(Sampling { seed: Some(43), ..how }));
        // a seed nobody chose is told, so that the run can be repeated
        let mut first = Sampler::new(Sampling { seed: None, ..how }).unwrap();
        let mut again = Sampler::new(Sampling { seed: Some(first.seed), ..how }).unwrap();
        assert!(first.describe().unwrap().ends_with(&format!("seed {}", first.seed)));
        for n in 0..200 {
            assert_eq!(first.pick(&made_up(n, 1000)), again.pick(&made_up(n, 1000)));
        }
    }

    #[test]
    fn temperature_0_is_the_likeliest_token() {
        // the cuts and the seed make no difference
        for how in [PLAIN, Sampling { top_k: 5, top_p: 0.3, min_p: 0.5, seed: None, ..PLAIN }] {
            let mut sampler = Sampler::new(Sampling { temp: 0.0, ..how }).unwrap();
            for n in 0..100 {
                let scores = made_up(n, 1000);
                assert_eq!(sampler.pick(&scores), argmax(&scores));
            }
            assert_eq!(sampler.pick(&[1.0, 5.0, 5.0, 2.0]), 1); // of two equals the first
            assert_eq!(sampler.describe(), None);
        }
    }

    #[test]
    fn top_k_keeps_the_k_likeliest() {
        let scores = scores(&[0.1, 0.4, 0.05, 0.3, 0.15]);
        let top_k = |top_k| kept(Sampling { top_k, ..PLAIN }, &scores);
        assert_eq!(top_k(1), [1]);
        assert_eq!(top_k(2), [1, 3]);
        assert_eq!(top_k(3), [1, 3, 4]);
        assert_eq!(top_k(5), [0, 1, 2, 3, 4]);
        assert_eq!(top_k(0), [0, 1, 2, 3, 4]); // no cut
        assert_eq!(top_k(99), [0, 1, 2, 3, 4]); // more than there are
    }

    #[test]
    fn top_p_keeps_the_fewest_that_add_up_to_p() {
        let scores = scores(&[0.1, 0.4, 0.05, 0.3, 0.15]);
        let top_p = |top_p| kept(Sampling { top_p, ..PLAIN }, &scores);
        assert_eq!(top_p(0.0), [1]); // one always stays
        assert_eq!(top_p(0.35), [1]);
        assert_eq!(top_p(0.45), [1, 3]); // 0.4 is not enough, 0.7 is
        assert_eq!(top_p(0.75), [1, 3, 4]);
        assert_eq!(top_p(0.9), [0, 1, 3, 4]);
        assert_eq!(top_p(0.97), [0, 1, 2, 3, 4]);
        assert_eq!(top_p(1.0), [0, 1, 2, 3, 4]); // no cut
    }

    #[test]
    fn min_p_keeps_the_tokens_near_the_likeliest() {
        let scores = scores(&[0.1, 0.4, 0.05, 0.3, 0.15]); // against 0.4: 0.25, 1, 0.125, 0.75, 0.375
        let min_p = |min_p| kept(Sampling { min_p, ..PLAIN }, &scores);
        assert_eq!(min_p(0.0), [0, 1, 2, 3, 4]); // no cut
        assert_eq!(min_p(0.1), [0, 1, 2, 3, 4]);
        assert_eq!(min_p(0.2), [0, 1, 3, 4]);
        assert_eq!(min_p(0.3), [1, 3, 4]);
        assert_eq!(min_p(0.5), [1, 3]);
        assert_eq!(min_p(1.0), [1]);
    }

    #[test]
    fn cuts_work_together() {
        let scores = scores(&[0.1, 0.5, 0.1, 0.3]);
        // of the two tokens top-k leaves the likeliest has 0.5 of 0.8, enough for a top-p of 0.6
        assert_eq!(kept(Sampling { top_k: 2, top_p: 0.6, ..PLAIN }, &scores), [1]);
        assert_eq!(kept(Sampling { top_p: 0.6, ..PLAIN }, &scores), [1, 3]);
        // the strictest of them decides
        assert_eq!(kept(Sampling { top_k: 3, top_p: 0.99, min_p: 0.5, ..PLAIN }, &scores), [1, 3]);
        assert_eq!(kept(Sampling { top_k: 1, top_p: 0.99, min_p: 0.1, ..PLAIN }, &scores), [1]);
        // the temperature comes after the cuts and does not move them
        for temp in [0.1, 1.0, 5.0] {
            assert_eq!(kept(Sampling { temp, top_p: 0.6, ..PLAIN }, &scores), [1, 3]);
            assert_eq!(kept(Sampling { temp, min_p: 0.5, ..PLAIN }, &scores), [1, 3]);
        }
    }

    #[test]
    fn top_p_matches_sorting_everything() {
        // the shortcut that sorts a part of the scores against the plain way, on long lists: a
        // few sure tokens, and thousands of nearly equal ones
        for (n, spread) in (0..10).flat_map(|n| [(n, 1.0), (n, 0.2)]) {
            let scores: Vec<f32> = made_up(n, 20_000).iter().map(|s| s * spread).collect();
            let mut order: Vec<u32> = (0..scores.len() as u32).collect();
            order.sort_by(|a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
            let weight = |id: &u32| (scores[*id as usize] as f64 - scores[order[0] as usize] as f64).exp();
            let total: f64 = order.iter().map(weight).sum();
            for top_p in [0.1, 0.5, 0.9, 0.99] {
                let mut sum = 0.0;
                let enough = |id: &u32| {
                    sum += weight(id);
                    sum >= top_p as f64 * total
                };
                let mut expected = order[..=order.iter().position(enough).unwrap()].to_vec();
                expected.sort();
                assert_eq!(kept(Sampling { top_p, ..PLAIN }, &scores), expected, "list {n} spread {spread}, top-p {top_p}");
            }
        }
    }

    #[test]
    fn tokens_come_as_often_as_they_are_likely() {
        let probabilities = [0.1, 0.4, 0.05, 0.3, 0.15];
        let scores = scores(&probabilities);
        for temp in [0.5, 1.0, 2.0] {
            // a temperature raises every probability to the power of 1 / temp
            let powers = probabilities.map(|p: f32| p.powf(1.0 / temp));
            let mut sampler = Sampler::new(Sampling { temp, ..PLAIN }).unwrap();
            let mut count = [0f32; 5];
            for _ in 0..100_000 {
                count[sampler.pick(&scores) as usize] += 1.0;
            }
            for (count, power) in count.iter().zip(powers) {
                let (got, expected) = (count / 100_000.0, power / powers.iter().sum::<f32>());
                assert!((got - expected).abs() < 0.005, "temperature {temp}: {got} of the draws, expected {expected}");
            }
        }
    }

    #[test]
    fn settings_out_of_range_are_refused() {
        for how in [
            Sampling { temp: -0.1, ..PLAIN },
            Sampling { temp: f32::NAN, ..PLAIN },
            Sampling { temp: f32::INFINITY, ..PLAIN },
            Sampling { top_p: 1.5, ..PLAIN },
            Sampling { top_p: -0.1, ..PLAIN },
            Sampling { min_p: 2.0, ..PLAIN },
            Sampling { min_p: f32::NAN, ..PLAIN },
        ] {
            assert!(Sampler::new(how).is_err(), "{how:?}");
        }
    }

    #[test]
    fn scores_that_are_not_numbers_do_no_harm() {
        let cuts = Sampling { top_k: 2, top_p: 0.9, min_p: 0.1, ..PLAIN };
        for how in [PLAIN, cuts, Sampling { temp: 1e-40, ..PLAIN }] {
            let mut sampler = Sampler::new(how).unwrap();
            for scores in [[f32::NAN; 4], [f32::NEG_INFINITY; 4], [f32::INFINITY, 0.0, f32::NAN, 1.0]] {
                assert!(sampler.pick(&scores) < 4);
            }
            // a token that cannot come never does
            assert!((0..100).all(|_| sampler.pick(&[f32::NEG_INFINITY, 1.0, 1.0, f32::NEG_INFINITY]) % 3 != 0));
        }
    }

    #[test]
    fn random_numbers_are_those_of_splitmix64() {
        let mut random = Random(1234567);
        assert_eq!([random.next(), random.next(), random.next()], [
            6457827717110365317,
            3203168211198807973,
            9817491932198370423
        ]);
    }
}

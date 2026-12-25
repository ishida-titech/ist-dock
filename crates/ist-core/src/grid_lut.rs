//! グリッド構築用のガウス 2 項の重み付き和。分子内 LUT や最終精密化とは独立。
//! 表面間距離 [-8, 8) Å を 1/64 Å ごとに分け、各区間の中心のテイラー係数を保持する。

use crate::scoring::{W_GAUSS1, W_GAUSS2};
use std::sync::OnceLock;
use wide::f64x4;

const SCALE: f64 = 64.0;
const HALF_RANGE: f64 = 8.0;
const N: usize = (2.0 * HALF_RANGE * SCALE) as usize;
const DEGREE: usize = 7;
type Coeffs = [f64; DEGREE + 1];

fn center(i: usize) -> f64 {
    (i as f64 + 0.5) / SCALE - HALF_RANGE
}

fn coefficients(i: usize) -> Coeffs {
    let x = center(i);
    let mut c = [0.0; DEGREE + 1];
    // g(x) = w exp(-a (x-b)²) の微分 g' = -2a (x-b) g から係数を漸化式で求める。
    for (weight, a, b) in [(W_GAUSS1, 4.0, 0.0), (W_GAUSS2, 0.25, 3.0)] {
        let t = x - b;
        let mut last = 0.0;
        let mut cur = weight * (-a * t * t).exp();
        for (j, value) in c.iter_mut().enumerate() {
            *value += cur;
            let next = -2.0 * a * (t * cur + last) / (j + 1) as f64;
            last = cur;
            cur = next;
        }
    }
    c
}

fn direct(d: f64) -> f64 {
    let u = 2.0 * d;
    let v = 0.5 * (d - 3.0);
    W_GAUSS1 * (-u * u).exp() + W_GAUSS2 * (-v * v).exp()
}

#[inline]
pub(crate) fn gaussian(d: f64x4) -> f64x4 {
    // 1024 区間 × 8 係数 × 8 バイト。初回の利用時だけ構築し全スレッドで共有。
    static LUT: OnceLock<Vec<Coeffs>> = OnceLock::new();
    let table = LUT.get_or_init(|| (0..N).map(coefficients).collect());
    f64x4::new(d.to_array().map(|x| {
        let i = ((x + HALF_RANGE) * SCALE) as usize;
        // 上端付近の丸めと、符号なし整数への変換で 0 になる下限未満を扱う。
        if i >= N || x < -HALF_RANGE {
            return direct(x);
        }
        let delta = x - center(i);
        let c = &table[i];
        let mut y = c[DEGREE];
        for j in (0..DEGREE).rev() {
            y = y.mul_add(delta, c[j]);
        }
        y
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_gaussian_sum_at_bins_and_boundaries() {
        for i in 0..N {
            let left = i as f64 / SCALE - HALF_RANGE;
            let xs = [left, center(i), left + 0.75 / SCALE, left + 1.0 / SCALE];
            let ys = gaussian(f64x4::new(xs)).to_array();
            for (x, y) in xs.into_iter().zip(ys) {
                assert!((y - direct(x)).abs() < 1e-15, "d={x}, value={y}");
            }
        }
        let xs = [-10.0, -8.01, 8.0, 9.0];
        assert_eq!(gaussian(f64x4::new(xs)).to_array(), xs.map(direct));
    }
}

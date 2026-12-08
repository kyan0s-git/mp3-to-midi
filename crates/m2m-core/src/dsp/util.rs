//! Small numeric helpers (filters, statistics, peak picking).

use std::collections::VecDeque;

pub fn percentile(xs: &[f32], q: f64) -> f32 {
    let mut v: Vec<f32> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let i = pos.floor() as usize;
    let f = (pos - i as f64) as f32;
    if i + 1 < v.len() {
        v[i] + (v[i + 1] - v[i]) * f
    } else {
        v[i]
    }
}

pub fn median(xs: &[f32]) -> f32 {
    percentile(xs, 50.0)
}

pub fn median_f64(xs: &[f64]) -> f64 {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

pub fn mean(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f32>() / xs.len() as f32
    }
}

/// Sliding maximum with window `size` centred on each sample ("nearest" edges).
pub fn max_filter(x: &[f32], size: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let left = size / 2;
    let right = size - 1 - left;
    let mut out = vec![0.0; n];
    let mut dq: VecDeque<usize> = VecDeque::new();
    // window for i is [i-left, i+right], clamped
    let mut next = 0usize;
    for i in 0..n {
        let hi = (i + right).min(n - 1);
        while next <= hi {
            while let Some(&b) = dq.back() {
                if x[b] <= x[next] {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(left);
        while let Some(&f) = dq.front() {
            if f < lo {
                dq.pop_front();
            } else {
                break;
            }
        }
        out[i] = x[*dq.front().unwrap()];
    }
    out
}

/// Sliding mean over a centred window (edges use the available samples).
pub fn mean_filter(x: &[f32], size: usize) -> Vec<f32> {
    let n = x.len();
    let mut cs = vec![0.0f64; n + 1];
    for i in 0..n {
        cs[i + 1] = cs[i] + x[i] as f64;
    }
    let left = size / 2;
    let right = size - 1 - left;
    (0..n)
        .map(|i| {
            let lo = i.saturating_sub(left);
            let hi = (i + right + 1).min(n);
            ((cs[hi] - cs[lo]) / (hi - lo) as f64) as f32
        })
        .collect()
}

/// Moving average ignoring NaNs; NaN input stays NaN.
pub fn nan_moving_average(x: &[f64], width: usize) -> Vec<f64> {
    if width <= 1 {
        return x.to_vec();
    }
    let n = x.len();
    let mut num = vec![0.0; n + 1];
    let mut den = vec![0.0; n + 1];
    for i in 0..n {
        let ok = x[i].is_finite();
        num[i + 1] = num[i] + if ok { x[i] } else { 0.0 };
        den[i + 1] = den[i] + if ok { 1.0 } else { 0.0 };
    }
    // np.convolve(mode="same") with an even/odd box of `width`
    let left = (width - 1) / 2;
    let right = width - 1 - left;
    let (left, right) = (right, left); // numpy 'same' centring
    (0..n)
        .map(|i| {
            if !x[i].is_finite() {
                return f64::NAN;
            }
            let lo = i.saturating_sub(left);
            let hi = (i + right + 1).min(n);
            let d = den[hi] - den[lo];
            if d > 0.0 {
                (num[hi] - num[lo]) / d
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Running median with a centred window of odd `size` (edges reflected).
pub fn median_filter(x: &[f32], size: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let half = size / 2;
    let get = |i: isize| -> f32 {
        // scipy 'reflect' mode: (d c b a | a b c d | d c b a)
        let mut j = i;
        let nn = n as isize;
        while j < 0 || j >= nn {
            if j < 0 {
                j = -j - 1;
            }
            if j >= nn {
                j = 2 * nn - j - 1;
            }
        }
        x[j as usize]
    };
    let mut win: Vec<f32> = Vec::with_capacity(size);
    let mut out = vec![0.0; n];
    // Sorted window updated incrementally (binary insertion / removal).
    for k in -(half as isize)..=(half as isize) {
        let v = get(k);
        let pos = win.partition_point(|&w| w < v);
        win.insert(pos, v);
    }
    for i in 0..n {
        out[i] = win[half];
        if i + 1 < n {
            let old = get(i as isize - half as isize);
            let pos = win.partition_point(|&w| w < old);
            win.remove(pos.min(win.len() - 1));
            let new = get(i as isize + half as isize + 1);
            let p2 = win.partition_point(|&w| w < new);
            win.insert(p2, new);
        }
    }
    out
}

/// librosa.util.peak_pick: x[n] = max(x[n-pre_max:n+post_max]),
/// x[n] >= mean(x[n-pre_avg:n+post_avg]) + delta, and n - previous >= wait.
pub fn peak_pick(x: &[f32], pre_max: usize, post_max: usize, pre_avg: usize, post_avg: usize, delta: f32, wait: usize) -> Vec<usize> {
    let n = x.len();
    let mut peaks = vec![];
    let mut last: Option<usize> = None;
    let mut cs = vec![0.0f64; n + 1];
    for i in 0..n {
        cs[i + 1] = cs[i] + x[i] as f64;
    }
    for i in 0..n {
        let lo = i.saturating_sub(pre_max);
        let hi = (i + post_max + 1).min(n);
        let mx = x[lo..hi].iter().copied().fold(f32::MIN, f32::max);
        if x[i] < mx {
            continue;
        }
        let alo = i.saturating_sub(pre_avg);
        let ahi = (i + post_avg + 1).min(n);
        let avg = ((cs[ahi] - cs[alo]) / (ahi - alo) as f64) as f32;
        if x[i] < avg + delta {
            continue;
        }
        if let Some(l) = last {
            if i - l <= wait {
                continue;
            }
        }
        peaks.push(i);
        last = Some(i);
    }
    peaks
}

pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let i = xs.partition_point(|&v| v <= x);
    let (x0, x1, y0, y1) = (xs[i - 1], xs[i], ys[i - 1], ys[i]);
    if x1 == x0 {
        y0
    } else {
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }
}

/// Index of the time in sorted `times` nearest to `t`.
pub fn nearest_index(times: &[f64], t: f64) -> usize {
    let i = times.partition_point(|&v| v < t);
    if i == 0 {
        0
    } else if i >= times.len() {
        times.len() - 1
    } else if (times[i] - t).abs() < (t - times[i - 1]).abs() {
        i
    } else {
        i - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters() {
        let x = [1.0, 5.0, 2.0, 8.0, 3.0, 0.0];
        assert_eq!(max_filter(&x, 3), vec![5.0, 5.0, 8.0, 8.0, 8.0, 3.0]);
        let m = median_filter(&x, 3);
        assert_eq!(m, vec![1.0, 2.0, 5.0, 3.0, 3.0, 0.0]);
        assert!((percentile(&x, 50.0) - 2.5).abs() < 1e-6);
        let p = peak_pick(&[0.0, 1.0, 0.0, 0.0, 2.0, 0.0], 1, 1, 1, 1, 0.1, 1);
        assert_eq!(p, vec![1, 4]);
    }
}

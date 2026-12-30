//! Simple reference models. A network is only useful if it beats these.

/// Ridge regression with an unpenalised intercept.
#[derive(Debug, Clone)]
pub struct Ridge {
    weights: Vec<f64>,
    intercept: f64,
}

impl Ridge {
    /// Fits on `train` with each penalty and keeps the one with the lowest `valid` error.
    /// Inputs are expected to be standardised.
    pub fn fit_best(train: (&[Vec<f32>], &[f64]), valid: (&[Vec<f32>], &[f64])) -> Self {
        let (x, y) = train;
        let width = x[0].len();
        let intercept = y.iter().sum::<f64>() / y.len() as f64;
        let means: Vec<f64> = (0..width).map(|j| x.iter().map(|r| r[j] as f64).sum::<f64>() / x.len() as f64).collect();

        let mut gram = vec![vec![0.0; width]; width];
        let mut moment = vec![0.0; width];
        for (row, target) in x.iter().zip(y) {
            let centred: Vec<f64> = row.iter().zip(&means).map(|(v, m)| *v as f64 - m).collect();
            for i in 0..width {
                moment[i] += centred[i] * (target - intercept);
                for j in 0..=i {
                    gram[i][j] += centred[i] * centred[j];
                }
            }
        }

        (1..=6)
            .map(|power| {
                let weights = solve(&gram, &moment, 10f64.powi(power));
                let shift: f64 = weights.iter().zip(&means).map(|(w, m)| w * m).sum();
                let model = Self { weights, intercept: intercept - shift };
                let error: f64 = valid.0.iter().zip(valid.1).map(|(r, t)| (model.predict(r) - t).powi(2)).sum();
                (error, model)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("there is at least one penalty")
            .1
    }

    pub fn predict(&self, row: &[f32]) -> f64 {
        self.intercept + row.iter().zip(&self.weights).map(|(v, w)| *v as f64 * w).sum::<f64>()
    }
}

/// Solves `(gram + penalty * I) w = moment` by Cholesky, reading only the lower triangle.
fn solve(gram: &[Vec<f64>], moment: &[f64], penalty: f64) -> Vec<f64> {
    let n = moment.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            l[i][j] = if i == j { (gram[i][i] + penalty - dot).sqrt() } else { (gram[i][j] - dot) / l[j][j] };
        }
    }
    let mut w = moment.to_vec();
    for i in 0..n {
        w[i] = (w[i] - (0..i).map(|k| l[i][k] * w[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..n).rev() {
        w[i] = (w[i] - (i + 1..n).map(|k| l[k][i] * w[k]).sum::<f64>()) / l[i][i];
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_recovers_a_linear_rule() {
        let x: Vec<Vec<f32>> = (0..2000).map(|i| vec![(i as f32 * 0.7).sin(), (i as f32 * 1.3).cos()]).collect();
        let y: Vec<f64> = x.iter().map(|r| 0.5 + 2.0 * r[0] as f64 - r[1] as f64).collect();
        let model = Ridge::fit_best((&x[..1500], &y[..1500]), (&x[1500..], &y[1500..]));
        assert!((model.predict(&[1.0, 1.0]) - 1.5).abs() < 0.05);
    }
}

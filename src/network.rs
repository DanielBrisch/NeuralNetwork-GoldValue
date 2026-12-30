//! LSTM network and its training loop, built on Burn.

use std::sync::Mutex;

use burn::{
    grad_clipping::GradientClippingConfig,
    module::Module,
    nn::{
        Linear, LinearConfig, Lstm, LstmConfig,
        loss::{MseLoss, Reduction},
    },
    optim::{AdamWConfig, GradientsParams},
    prelude::*,
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

/// Network size and training settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub hidden: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub max_epochs: usize,
    /// Epochs without a better validation loss before training stops.
    pub patience: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { hidden: 32, batch_size: 64, learning_rate: 1e-3, weight_decay: 1e-3, max_epochs: 40, patience: 6 }
    }
}

/// Input windows, each flattened to `window * features` values, and their targets.
#[derive(Debug, Clone)]
pub struct Samples {
    pub x: Vec<Vec<f32>>,
    pub y: Vec<f32>,
    pub window: usize,
}

impl Samples {
    fn inputs(&self, rows: &[usize], device: &Device) -> Tensor<3> {
        let features = self.x[0].len() / self.window;
        let values: Vec<f32> = rows.iter().flat_map(|&i| self.x[i].iter().copied()).collect();
        Tensor::from_data(TensorData::new(values, [rows.len(), self.window, features]), device)
    }

    fn targets(&self, rows: &[usize], device: &Device) -> Tensor<2> {
        let values: Vec<f32> = rows.iter().map(|&i| self.y[i]).collect();
        Tensor::from_data(TensorData::new(values, [rows.len(), 1]), device)
    }
}

/// One LSTM layer followed by a linear output.
#[derive(Module, Debug)]
pub struct Network {
    lstm: Lstm,
    output: Linear,
}

impl Network {
    fn new(features: usize, hidden: usize, device: &Device) -> Self {
        Self {
            lstm: LstmConfig::new(features, hidden, true).init(device),
            output: LinearConfig::new(hidden, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<2> {
        let (_, state) = self.lstm.forward(x, None);
        self.output.forward(state.hidden)
    }

    /// Forecasts every sample, ignoring its target.
    pub fn predict(&self, samples: &Samples) -> Vec<f32> {
        let device = Device::flex();
        let rows: Vec<usize> = (0..samples.x.len()).collect();
        rows.chunks(512)
            .flat_map(|chunk| {
                self.forward(samples.inputs(chunk, &device))
                    .into_data()
                    .try_into_vec::<f32>()
                    .expect("the network outputs f32 values")
            })
            .collect()
    }
}

/// Losses after one epoch.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Epoch {
    pub epoch: usize,
    pub train: f64,
    pub valid: f64,
}

/// Burn draws initial weights from a generator shared by all threads, so runs that train
/// in parallel must take turns to stay reproducible.
static INIT: Mutex<()> = Mutex::new(());

/// Trains a network and returns its best version by validation loss.
pub fn train(train: &Samples, valid: &Samples, settings: &Settings, seed: u64) -> (Network, Vec<Epoch>) {
    let device = Device::flex().autodiff();
    let features = train.x[0].len() / train.window;
    let mut model = {
        let _guard = INIT.lock().unwrap();
        device.seed(seed);
        let model = Network::new(features, settings.hidden, &device);
        // Weights are created on first use, so use them before releasing the lock.
        model.forward(train.inputs(&[0], &device)).into_data();
        model
    };
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(settings.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
        .init();

    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..train.x.len()).collect();
    let mut history: Vec<Epoch> = Vec::new();
    let mut best = (f64::INFINITY, 0, model.valid());

    for epoch in 1..=settings.max_epochs {
        order.shuffle(&mut rng);
        let mut total = 0.0;
        for rows in order.chunks(settings.batch_size) {
            let output = model.forward(train.inputs(rows, &device));
            let loss = MseLoss::new().forward(output, train.targets(rows, &device), Reduction::Mean);
            total += loss.clone().into_scalar::<f32>() as f64 * rows.len() as f64;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(settings.learning_rate, model, grads);
        }

        let snapshot = model.valid();
        let errors = snapshot.predict(valid).into_iter().zip(&valid.y).map(|(p, y)| ((p - y) as f64).powi(2));
        let valid_loss = errors.sum::<f64>() / valid.y.len() as f64;
        history.push(Epoch { epoch, train: total / order.len() as f64, valid: valid_loss });

        if valid_loss < best.0 {
            best = (valid_loss, epoch, snapshot);
        } else if epoch - best.1 >= settings.patience {
            break;
        }
    }
    (best.2, history)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target is the last value of the window, which an LSTM learns easily.
    fn copy_task(n: usize, offset: usize) -> Samples {
        let value = |i: usize| ((i + offset) as f32 * 1.7).sin();
        let x: Vec<Vec<f32>> = (0..n).map(|i| (i..i + 5).map(value).collect()).collect();
        let y = x.iter().map(|w| w[4]).collect();
        Samples { x, y, window: 5 }
    }

    #[test]
    fn training_learns_and_is_reproducible() {
        let settings = Settings { hidden: 8, learning_rate: 1e-2, max_epochs: 15, ..Default::default() };
        let (fit, held_out) = (copy_task(600, 0), copy_task(100, 5000));
        let (model, history) = train(&fit, &held_out, &settings, 7);
        assert!(history.last().unwrap().valid < 0.1 * history[0].train, "{history:?}");

        let (again, _) = train(&fit, &held_out, &settings, 7);
        assert_eq!(model.predict(&held_out), again.predict(&held_out));
    }
}

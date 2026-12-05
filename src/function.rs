use crate::tensor::Tensor;

pub fn softmax(t: &Tensor) -> Tensor {
    let cols = *t.shape.last().expect("shape cannot be empty");
    let mut data = Vec::with_capacity(t.data.len());

    for row in t.data.chunks(cols) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        data.extend(exps.into_iter().map(|e| e / sum));
    }

    Tensor {
        data,
        shape: t.shape.clone(),
    }
}

pub fn cross_entropy(y_one_hot: &Tensor, y_pred: &Tensor) -> f32 {
    assert_eq!(y_one_hot.shape, y_pred.shape);
    let batch_size = y_pred.shape[0] as f32;

    let sum: f32 = y_pred
        .data
        .iter()
        .zip(&y_one_hot.data)
        .map(|(&p, &y)| if y > 0.0 { -y * p.max(1e-7).ln() } else { 0.0 })
        .sum();

    sum / batch_size
}

pub fn one_hot(labels: &[usize], num_classes: usize) -> Tensor {
    let batch_size = labels.len();
    let mut data = vec![0.0; batch_size * num_classes];
    for (row, &label) in labels.iter().enumerate() {
        assert!(label < num_classes);
        data[row * num_classes + label] = 1.0;
    }
    Tensor::new(data, vec![batch_size, num_classes])
}
